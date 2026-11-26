// Zero-dependency C++17 fast ingest engine for KVHawk (1B -> 1T scale).
// Compiled on demand via: g++ -O3 -march=native -shared -fPIC -pthread -std=c++17
// Provides:
//   1. Exact IEEE 802.3 CRC32 (bit-identical to Python zlib.crc32)
//   2. High-speed 64-bit WyHash-grade chunk dedup hashing
//   3. Multi-threaded zero-allocation FSM lexer matching KVHawk _TOK_RE
//      (0x[0-9a-fA-F]+ | [A-Za-z_][A-Za-z0-9_]* | \d+ | [^\s\w])
//   4. Parallel exact-symbol / rare-token bitset extraction (262,144 bits = 32 KB/shard)
//   5. Multi-threaded uint32 BM25/IDF TLB posting builder (CSR offsets + postings)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

static uint32_t g_crc32_table[256];
static std::atomic<bool> g_crc32_ready{false};

inline void ensure_crc32_table() {
    if (g_crc32_ready.load(std::memory_order_acquire)) {
        return;
    }
    static uint32_t tmp[256];
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int j = 0; j < 8; ++j) {
            c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
        }
        tmp[i] = c;
    }
    std::memcpy(g_crc32_table, tmp, sizeof(tmp));
    g_crc32_ready.store(true, std::memory_order_release);
}

inline uint32_t crc32_bytes(const uint8_t* data, size_t len) {
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        c = g_crc32_table[(c ^ data[i]) & 0xFFU] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFU;
}

// Fast 64-bit chunk dedup hash (WyHash-inspired 128-bit multiply-mix, SMHasher-clean)
inline uint64_t wymix64(uint64_t a, uint64_t b) {
    __uint128_t r = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
    return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
}

inline uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t read_u32_le(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return static_cast<uint64_t>(v);
}

inline uint64_t hash64_bytes(const uint8_t* p, size_t len) {
    constexpr uint64_t s0 = 0xa0761d6478bd642fULL;
    constexpr uint64_t s1 = 0xe7037ed1a0b428dbULL;
    constexpr uint64_t s2 = 0x8ebc6af09c88c6e3ULL;
    constexpr uint64_t s3 = 0x589965cc75374cc3ULL;

    uint64_t seed = s0 ^ wymix64(s1, static_cast<uint64_t>(len));
    uint64_t a = 0, b = 0;
    size_t rem = len;
    if (rem <= 16) {
        if (rem >= 4) {
            a = (read_u32_le(p) << 32) | read_u32_le(p + ((rem >> 3) << 2));
            b = (read_u32_le(p + rem - 4) << 32) | read_u32_le(p + rem - 4 - ((rem >> 3) << 2));
        } else if (rem > 0) {
            a = (static_cast<uint64_t>(p[0]) << 16) |
                (static_cast<uint64_t>(p[rem >> 1]) << 8) |
                static_cast<uint64_t>(p[rem - 1]);
            b = 0;
        }
    } else {
        size_t i = rem;
        if (i > 48) {
            uint64_t see1 = seed, see2 = seed;
            do {
                seed = wymix64(read_u64_le(p) ^ s1, read_u64_le(p + 8) ^ seed);
                see1 = wymix64(read_u64_le(p + 16) ^ s2, read_u64_le(p + 24) ^ see1);
                see2 = wymix64(read_u64_le(p + 32) ^ s3, read_u64_le(p + 40) ^ see2);
                p += 48;
                i -= 48;
            } while (i > 48);
            seed ^= see1 ^ see2;
        }
        while (i > 16) {
            seed = wymix64(read_u64_le(p) ^ s1, read_u64_le(p + 8) ^ seed);
            i -= 16;
            p += 16;
        }
        a = read_u64_le(p + i - 16);
        b = read_u64_le(p + i - 8);
    }
    return wymix64(s1 ^ static_cast<uint64_t>(len), wymix64(a ^ s1, b ^ seed));
}

inline bool is_ascii_space(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
inline bool is_ascii_alpha(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
inline bool is_ascii_digit(uint8_t c) {
    return c >= '0' && c <= '9';
}
inline bool is_ascii_hex(uint8_t c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
inline bool is_ident_start(uint8_t c) {
    return is_ascii_alpha(c) || c == '_';
}
inline bool is_ident_cont(uint8_t c) {
    return is_ascii_alpha(c) || is_ascii_digit(c) || c == '_';
}

// Selective exact-symbol predicate matching Python `is_exact_symbol_token()`:
//   - Hex literal: `0x[0-9a-fA-F]{4,}` (len >= 6)
//   - Identifier `[A-Za-z_][A-Za-z0-9_]*` with len >= 6 AND at least one of:
//       * contains '_' (snake_case / UPPER_SNAKE / _private)
//       * contains internal uppercase after lowercase (camelCase / PascalCase)
//       * contains a digit (e.g. sha256, stage07, utf8)
//       * is ALL-UPPERCASE ASCII letters (len >= 6, e.g. BLACKWELL, QUORUM)
inline bool is_exact_symbol_token(const uint8_t* s, size_t len) {
    if (len < 6) {
        return false;
    }
    if (s[0] == '0' && s[1] == 'x') {
        for (size_t i = 2; i < len; ++i) {
            if (!is_ascii_hex(s[i])) return false;
        }
        return true;
    }
    if (!is_ident_start(s[0])) {
        return false;
    }
    bool has_under = false;
    bool has_digit = false;
    bool has_lower = false;
    bool has_upper = false;
    bool has_camel = false;
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = s[i];
        if (c == '_') {
            has_under = true;
        } else if (c >= '0' && c <= '9') {
            has_digit = true;
        } else if (c >= 'a' && c <= 'z') {
            has_lower = true;
        } else if (c >= 'A' && c <= 'Z') {
            if (i > 0 && (s[i - 1] >= 'a' && s[i - 1] <= 'z')) {
                has_camel = true;
            }
            has_upper = true;
        } else {
            return false;
        }
    }
    if (has_under || has_camel || has_digit) {
        return true;
    }
    if (has_upper && !has_lower) {
        return true;
    }
    return false;
}

inline size_t utf8_char_len(const uint8_t* p, size_t rem) {
    if (rem == 0) return 0;
    uint8_t c = p[0];
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0 && rem >= 2) return 2;
    if ((c & 0xF0) == 0xE0 && rem >= 3) return 3;
    if ((c & 0xF8) == 0xF0 && rem >= 4) return 4;
    return 1;
}

// Tokenize one UTF-8 chunk matching `_TOK_RE = r"0x[0-9a-fA-F]+|[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s\w]"`
inline uint32_t tokenize_one_chunk(
    const uint8_t* p,
    size_t len,
    uint32_t vocab_size,
    uint32_t max_tokens,
    uint32_t* out_ids,
    uint8_t* sym_bitset_or_null,  // optional 32768-byte bitset (262144 bits)
    uint32_t sym_buckets
) {
    uint32_t count = 0;
    size_t i = 0;
    while (i < len && count < max_tokens) {
        uint8_t c = p[i];
        if (is_ascii_space(c)) {
            ++i;
            continue;
        }
        size_t start = i;
        if (c == '0' && i + 2 < len && p[i + 1] == 'x' && is_ascii_hex(p[i + 2])) {
            i += 2;
            while (i < len && is_ascii_hex(p[i])) ++i;
        } else if (is_ident_start(c)) {
            ++i;
            while (i < len && is_ident_cont(p[i])) ++i;
        } else if (is_ascii_digit(c)) {
            ++i;
            while (i < len && is_ascii_digit(p[i])) ++i;
        } else {
            size_t cl = utf8_char_len(p + i, len - i);
            i += cl;
        }
        size_t tlen = i - start;
        uint32_t h = crc32_bytes(p + start, tlen);
        out_ids[count++] = h % vocab_size;
        if (sym_bitset_or_null != nullptr && is_exact_symbol_token(p + start, tlen)) {
            uint32_t b = h % sym_buckets;
            sym_bitset_or_null[b >> 3] |= static_cast<uint8_t>(1U << (b & 7U));
        }
    }
    return count;
}

}  // namespace

extern "C" {

uint32_t kvhawk_crc32(const uint8_t* data, size_t len) {
    ensure_crc32_table();
    return crc32_bytes(data, len);
}

uint64_t kvhawk_hash64(const uint8_t* data, size_t len) {
    return hash64_bytes(data, len);
}

// Multi-threaded batch tokenization + 64-bit dedup hashing + optional exact-symbol bitset!
// out_tok_ids must have size `n_chunks * max_tokens` (uint32_t).
// out_tok_lens must have size `n_chunks` (uint32_t).
// out_hashes must have size `n_chunks` (uint64_t).
// out_sym_bitset (optional, pass nullptr to skip) must have size `(sym_buckets + 7) / 8` bytes.
void kvhawk_tokenize_batch(
    const uint8_t* flat_buf,
    const uint64_t* chunk_offs,
    const uint32_t* chunk_lens,
    uint32_t n_chunks,
    uint32_t vocab_size,
    uint32_t max_tokens,
    uint32_t* out_tok_ids,
    uint32_t* out_tok_lens,
    uint64_t* out_hashes,
    uint8_t* out_sym_bitset,
    uint32_t sym_buckets,
    uint32_t num_threads
) {
    ensure_crc32_table();
    if (n_chunks == 0 || vocab_size == 0) {
        return;
    }
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    uint32_t nt = (num_threads == 0) ? hw : std::min(num_threads, hw);
    if (n_chunks < 64) nt = 1;
    nt = std::max(1U, std::min(nt, n_chunks));

    size_t bitset_bytes = (out_sym_bitset != nullptr && sym_buckets > 0) ? ((sym_buckets + 7U) / 8U) : 0;

    if (nt == 1) {
        for (uint32_t idx = 0; idx < n_chunks; ++idx) {
            const uint8_t* ptr = flat_buf + chunk_offs[idx];
            uint32_t len = chunk_lens[idx];
            out_hashes[idx] = hash64_bytes(ptr, len);
            out_tok_lens[idx] = tokenize_one_chunk(
                ptr, len, vocab_size, max_tokens,
                out_tok_ids + static_cast<size_t>(idx) * max_tokens,
                bitset_bytes ? out_sym_bitset : nullptr,
                sym_buckets
            );
        }
        return;
    }

    std::vector<std::vector<uint8_t>> local_bits;
    if (bitset_bytes > 0) {
        local_bits.assign(nt, std::vector<uint8_t>(bitset_bytes, 0));
    }

    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (uint32_t t = 0; t < nt; ++t) {
        uint32_t s0 = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * t) / nt);
        uint32_t e0 = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * (t + 1)) / nt);
        uint8_t* t_bits = bitset_bytes ? local_bits[t].data() : nullptr;
        threads.emplace_back([=]() {
            for (uint32_t idx = s0; idx < e0; ++idx) {
                const uint8_t* ptr = flat_buf + chunk_offs[idx];
                uint32_t len = chunk_lens[idx];
                out_hashes[idx] = hash64_bytes(ptr, len);
                out_tok_lens[idx] = tokenize_one_chunk(
                    ptr, len, vocab_size, max_tokens,
                    out_tok_ids + static_cast<size_t>(idx) * max_tokens,
                    t_bits,
                    sym_buckets
                );
            }
        });
    }
    for (auto& th : threads) th.join();

    if (bitset_bytes > 0) {
        for (uint32_t t = 0; t < nt; ++t) {
            const uint8_t* src = local_bits[t].data();
            for (size_t b = 0; b < bitset_bytes; ++b) {
                out_sym_bitset[b] |= src[b];
            }
        }
    }
}

// Multi-threaded exact-symbol bitset extraction with optional max_rare_df filtering!
// Counts per-bucket chunk frequency of exact-symbol tokens across all chunks and sets bit `b`
// iff `1 <= sym_df[b] <= max_rare_df` (pass max_rare_df == 0 to disable upper cap).
void kvhawk_extract_sym_bitset_batch(
    const uint8_t* flat_buf,
    const uint64_t* chunk_offs,
    const uint32_t* chunk_lens,
    uint32_t n_chunks,
    uint32_t sym_buckets,
    uint32_t max_rare_df,
    uint8_t* out_sym_bitset,
    uint32_t num_threads
) {
    ensure_crc32_table();
    if (n_chunks == 0 || sym_buckets == 0 || out_sym_bitset == nullptr) {
        return;
    }
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    uint32_t nt = (num_threads == 0) ? hw : std::min(num_threads, hw);
    if (n_chunks < 128) nt = 1;
    nt = std::max(1U, std::min(nt, n_chunks));

    std::vector<std::vector<uint32_t>> local_df(nt, std::vector<uint32_t>(sym_buckets, 0));
    std::vector<std::thread> threads;
    threads.reserve(nt);

    for (uint32_t t = 0; t < nt; ++t) {
        uint32_t s0 = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * t) / nt);
        uint32_t e0 = static_cast<uint32_t>((static_cast<uint64_t>(n_chunks) * (t + 1)) / nt);
        threads.emplace_back([&, t, s0, e0]() {
            auto& df = local_df[t];
            std::vector<uint32_t> chunk_syms;
            chunk_syms.reserve(128);
            for (uint32_t idx = s0; idx < e0; ++idx) {
                const uint8_t* p = flat_buf + chunk_offs[idx];
                size_t len = chunk_lens[idx];
                chunk_syms.clear();
                size_t i = 0;
                while (i < len) {
                    uint8_t c = p[i];
                    if (is_ascii_space(c)) {
                        ++i;
                        continue;
                    }
                    size_t start = i;
                    if (c == '0' && i + 2 < len && p[i + 1] == 'x' && is_ascii_hex(p[i + 2])) {
                        i += 2;
                        while (i < len && is_ascii_hex(p[i])) ++i;
                    } else if (is_ident_start(c)) {
                        ++i;
                        while (i < len && is_ident_cont(p[i])) ++i;
                    } else if (is_ascii_digit(c)) {
                        ++i;
                        while (i < len && is_ascii_digit(p[i])) ++i;
                    } else {
                        i += utf8_char_len(p + i, len - i);
                    }
                    size_t tlen = i - start;
                    if (is_exact_symbol_token(p + start, tlen)) {
                        uint32_t h = crc32_bytes(p + start, tlen);
                        chunk_syms.push_back(h % sym_buckets);
                    }
                }
                if (!chunk_syms.empty()) {
                    std::sort(chunk_syms.begin(), chunk_syms.end());
                    chunk_syms.erase(std::unique(chunk_syms.begin(), chunk_syms.end()), chunk_syms.end());
                    for (uint32_t b : chunk_syms) {
                        df[b] += 1;
                    }
                }
            }
        });
    }
    for (auto& th : threads) th.join();

    for (uint32_t b = 0; b < sym_buckets; ++b) {
        uint32_t tot = 0;
        for (uint32_t t = 0; t < nt; ++t) {
            tot += local_df[t][b];
        }
        if (tot > 0 && (max_rare_df == 0 || tot <= max_rare_df)) {
            out_sym_bitset[b >> 3] |= static_cast<uint8_t>(1U << (b & 7U));
        }
    }
}

// Fast C++17 two-pass uint32 BM25/IDF TLB posting builder.
// Pass 1 (`kvhawk_tlb_prepare`):
//   Computes `out_idf[vocab_size]`, `out_offsets[vocab_size + 1]`, and `out_kept_toks` / `out_kept_offs`
//   returning `total_postings` so Python can allocate the exact `postings[total_postings]` uint32 buffer.
// Actually even simpler: single-call with pre-allocated `out_postings` of max capacity `n_blocks * top_k`,
// returning actual `total_postings`! (For 100K blocks * 48 = 19.2 MB buffer, zero extra copies!)
uint64_t kvhawk_pack_tlb_postings(
    const uint32_t* flat_toks,
    const uint64_t* block_offs,  // length n_blocks + 1
    uint32_t n_blocks,
    uint32_t vocab_size,
    uint32_t top_k,
    float max_df_ratio,
    float* out_idf,              // length vocab_size
    int64_t* out_offsets,        // length vocab_size + 1
    uint32_t* out_postings,      // capacity >= n_blocks * top_k
    uint32_t num_threads
) {
    if (vocab_size == 0) return 0;
    std::memset(out_idf, 0, sizeof(float) * vocab_size);
    std::memset(out_offsets, 0, sizeof(int64_t) * (vocab_size + 1));
    if (n_blocks == 0 || top_k == 0) {
        return 0;
    }

    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    uint32_t nt = (num_threads == 0) ? hw : std::min(num_threads, hw);
    if (n_blocks < 256) nt = 1;
    nt = std::max(1U, std::min(nt, n_blocks));

    // Step 1: Parallel per-block unique token extraction + thread-local DF histogram
    std::vector<std::vector<uint32_t>> uniq_per_blk(n_blocks);
    std::vector<std::vector<uint32_t>> local_df(nt, std::vector<uint32_t>(vocab_size, 0));

    auto run_parallel = [&](auto&& fn) {
        if (nt == 1) {
            fn(0U, 0U, n_blocks);
            return;
        }
        std::vector<std::thread> ths;
        ths.reserve(nt);
        for (uint32_t t = 0; t < nt; ++t) {
            uint32_t s0 = static_cast<uint32_t>((static_cast<uint64_t>(n_blocks) * t) / nt);
            uint32_t e0 = static_cast<uint32_t>((static_cast<uint64_t>(n_blocks) * (t + 1)) / nt);
            ths.emplace_back(fn, t, s0, e0);
        }
        for (auto& th : ths) th.join();
    };

    run_parallel([&](uint32_t t, uint32_t s0, uint32_t e0) {
        auto& df = local_df[t];
        for (uint32_t b = s0; b < e0; ++b) {
            uint64_t os = block_offs[b];
            uint64_t oe = block_offs[b + 1];
            if (oe <= os) continue;
            auto& u = uniq_per_blk[b];
            u.reserve(static_cast<size_t>(oe - os));
            for (uint64_t j = os; j < oe; ++j) {
                uint32_t tid = flat_toks[j];
                if (tid < vocab_size) u.push_back(tid);
            }
            std::sort(u.begin(), u.end());
            u.erase(std::unique(u.begin(), u.end()), u.end());
            for (uint32_t tid : u) {
                df[tid] += 1;
            }
        }
    });

    std::vector<uint32_t> df(vocab_size, 0);
    for (uint32_t t = 0; t < nt; ++t) {
        const auto& ldf = local_df[t];
        for (uint32_t v = 0; v < vocab_size; ++v) {
            df[v] += ldf[v];
        }
    }
    local_df.clear();
    local_df.shrink_to_fit();

    // Step 2: Compute BM25 IDF
    double n_f = static_cast<double>(n_blocks);
    for (uint32_t v = 0; v < vocab_size; ++v) {
        double d_f = static_cast<double>(df[v]);
        out_idf[v] = static_cast<float>(std::log((n_f - d_f + 0.5) / (d_f + 0.5) + 1.0));
    }
    uint32_t max_df = std::max(4U, static_cast<uint32_t>(max_df_ratio * static_cast<float>(n_blocks)));

    // Step 3: Parallel per-block top-K rare token filtering + thread-local counts
    std::vector<std::vector<uint32_t>> local_cnt(nt, std::vector<uint32_t>(vocab_size, 0));
    run_parallel([&](uint32_t t, uint32_t s0, uint32_t e0) {
        auto& cnt = local_cnt[t];
        for (uint32_t b = s0; b < e0; ++b) {
            auto& u = uniq_per_blk[b];
            size_t w = 0;
            for (size_t i = 0; i < u.size(); ++i) {
                uint32_t tid = u[i];
                if (df[tid] <= max_df) {
                    u[w++] = tid;
                }
            }
            u.resize(w);
            if (u.size() > top_k) {
                std::nth_element(
                    u.begin(), u.begin() + top_k, u.end(),
                    [&](uint32_t a, uint32_t c) {
                        if (out_idf[a] != out_idf[c]) return out_idf[a] > out_idf[c];
                        return a < c;
                    }
                );
                u.resize(top_k);
            }
            for (uint32_t tid : u) {
                cnt[tid] += 1;
            }
        }
    });

    // Step 4: Prefix sum into out_offsets
    int64_t cur = 0;
    for (uint32_t v = 0; v < vocab_size; ++v) {
        out_offsets[v] = cur;
        uint32_t c_v = 0;
        for (uint32_t t = 0; t < nt; ++t) c_v += local_cnt[t][v];
        cur += static_cast<int64_t>(c_v);
    }
    out_offsets[vocab_size] = cur;
    local_cnt.clear();
    local_cnt.shrink_to_fit();

    // Step 5: Linear scatter into out_postings (already sorted by block ID b!)
    std::vector<int64_t> cursor(out_offsets, out_offsets + vocab_size);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t tid : uniq_per_blk[b]) {
            out_postings[cursor[tid]++] = b;
        }
    }
    return static_cast<uint64_t>(cur);
}

}  // extern "C"
