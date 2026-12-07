"""KVHawk v2.1.1 Phase 0: Suite A (Blind-Query 3-Hop) & Suite B (MVCC Multi-File Debug) Benchmarks.

STRICT ZERO_TORCH_OK: Pure Python stdlib + NumPy. Never imports torch or triton.
"""

from __future__ import annotations

import hashlib
import math
import random
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Operating Point A1 & A2 Memory-Parity Accounting Helpers (Suite A)
# ---------------------------------------------------------------------------

BF16_BITS_PER_CHANNEL: float = 16.0
DEFAULT_3BIT_EFF_BITS: float = 3.25


def kv_ram_bytes_bf16(
    num_tokens: int,
    *,
    num_layers: int = 26,
    num_kv_heads: int = 4,
    head_dim: int = 256,
) -> int:
    """Exact Consumer KV-RAM footprint in bytes for BF16 KV tokens (K + V)."""
    return int(num_tokens) * int(num_layers) * 2 * int(num_kv_heads) * int(head_dim) * 2


def kv_ram_bytes_3bit(
    num_slots: int,
    *,
    num_layers: int = 26,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    eff_bits_per_channel: float = DEFAULT_3BIT_EFF_BITS,
) -> float:
    """Consumer KV-RAM footprint in bytes for 3-bit `pure3b_lloyd_max` `.kvlayer` slots (K + V)."""
    return (
        float(num_slots)
        * float(num_layers)
        * 2.0
        * float(num_kv_heads)
        * float(head_dim)
        * (float(eff_bits_per_channel) / 8.0)
    )


def operating_point_a1_budget(
    bf16_summary_tokens: int = 1024,
    *,
    still_slots: int = 256,
    num_layers: int = 26,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    eff_bits_per_channel: float = DEFAULT_3BIT_EFF_BITS,
) -> dict[str, float]:
    """Compute Operating Point A1 (Consumer KV-RAM Byte Parity) accounting metrics."""
    bf16_bytes = float(
        kv_ram_bytes_bf16(
            bf16_summary_tokens,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
    )
    delta_bytes = kv_ram_bytes_3bit(
        still_slots,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        eff_bits_per_channel=eff_bits_per_channel,
    )
    compression_ratio = BF16_BITS_PER_CHANNEL / float(eff_bits_per_channel)
    parity_3bit_slots = float(bf16_summary_tokens) * compression_ratio
    fraction_of_bf16_ram = delta_bytes / bf16_bytes if bf16_bytes > 0 else 0.0
    return {
        "bf16_summary_tokens": float(bf16_summary_tokens),
        "bf16_kv_ram_bytes": bf16_bytes,
        "still_slots": float(still_slots),
        "delta_3bit_kv_ram_bytes": delta_bytes,
        "eff_bits_per_channel": float(eff_bits_per_channel),
        "compression_ratio_vs_bf16": compression_ratio,
        "parity_3bit_slots": parity_3bit_slots,
        "delta_fraction_of_bf16_ram": fraction_of_bf16_ram,
    }


def operating_point_a2_comparison(
    still_slots: int = 256,
    text_budgets: Sequence[int] = (256, 1024, 4096),
    *,
    num_layers: int = 26,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    eff_bits_per_channel: float = DEFAULT_3BIT_EFF_BITS,
) -> dict[int, dict[str, float]]:
    """Compute Operating Point A2 (Sequence-Slot Parity) comparison across text budgets."""
    out: dict[int, dict[str, float]] = {}
    for b_tok in text_budgets:
        stats = operating_point_a1_budget(
            bf16_summary_tokens=int(b_tok),
            still_slots=still_slots,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            eff_bits_per_channel=eff_bits_per_channel,
        )
        stats["slot_ratio_vs_text"] = float(still_slots) / float(b_tok)
        out[int(b_tok)] = stats
    return out


# ---------------------------------------------------------------------------
# Suite A: Circuit-Depth Bounded Blind-Query Synthesis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuiteAShard:
    """Single disjoint Explorer shard containing a 2-hop chain buried in distractors."""

    shard_id: int
    explorer_role: str
    text: str
    root_entity: str
    hop1_entity: str
    hop2_value: int
    entity_uuids: frozenset[str]
    distractor_count: int
    approx_tokens: int


@dataclass(frozen=True)
class SuiteATask:
    """Suite A 3-hop blind-query synthesis task (2 intra-shard hops + 1 cross-shard join)."""

    task_id: str
    seed: int
    num_shards: int
    shards: tuple[SuiteAShard, ...]
    active_shard_pair: tuple[int, int]
    join_predicate: str
    blind_query: str
    expected_answer: str
    ground_truth_chains: dict[int, tuple[str, str, int]]

    @property
    def all_entity_uuids(self) -> frozenset[str]:
        union: set[str] = set()
        for s in self.shards:
            union.update(s.entity_uuids)
        return frozenset(union)

    def verify(self, predicted_answer: str) -> bool:
        return predicted_answer.strip() == self.expected_answer.strip()


class SuiteABlindQueryGenerator:
    """Deterministic, contamination-free Suite A generator with fresh UUID isomorphism per seed."""

    JOIN_PREDICATES: tuple[str, ...] = ("SUM", "ABS_DIFF", "MOD_PRODUCT", "MAX_ROOT")

    def __init__(
        self,
        *,
        num_shards: int = 2,
        distractors_per_shard: int = 40,
        record_padding_fields: int = 4,
    ) -> None:
        if num_shards not in (2, 4):
            raise ValueError(f"Suite A requires num_shards in {{2, 4}}, got {num_shards}")
        if distractors_per_shard < 2:
            raise ValueError("distractors_per_shard must be >= 2")
        self.num_shards = int(num_shards)
        self.distractors_per_shard = int(distractors_per_shard)
        self.record_padding_fields = int(record_padding_fields)

    @staticmethod
    def _fresh_uuid(rng: random.Random) -> str:
        return str(uuid.UUID(int=rng.getrandbits(128), version=4))

    def _build_shard(
        self,
        rng: random.Random,
        shard_id: int,
        seed: int,
    ) -> SuiteAShard:
        used_uuids: set[str] = set()

        def next_entity(tag: str) -> str:
            uid = self._fresh_uuid(rng)
            used_uuids.add(uid)
            return f"{tag}_{uid}"

        # True 2-hop target chain: e_0 -> e_1 -> e_2
        root_entity = next_entity(f"ENT_S{shard_id}")
        hop1_entity = next_entity(f"ALI_S{shard_id}")
        hop2_value = rng.randint(100, 9999)

        records: list[str] = []

        # Plant the 2-hop chain as two separated records (must resolve hop 1 before hop 2)
        pad_a = " | ".join(
            f"meta_{j}={rng.randint(1000, 9999)}" for j in range(self.record_padding_fields)
        )
        pad_b = " | ".join(
            f"attr_{j}={rng.randint(1000, 9999)}" for j in range(self.record_padding_fields)
        )
        records.append(
            f"[ROUTE_BIND] src={root_entity} -> delegate={hop1_entity} | shard={shard_id} | {pad_a}"
        )
        records.append(
            f"[METRIC_LEAF] handle={hop1_entity} => metric_val={hop2_value} | shard={shard_id} | {pad_b}"
        )

        # Bury in structurally identical 2-hop distractor chains
        for d_idx in range(self.distractors_per_shard):
            d_root = next_entity(f"ENT_S{shard_id}")
            d_hop1 = next_entity(f"ALI_S{shard_id}")
            d_val = rng.randint(100, 9999)
            d_pad1 = " | ".join(
                f"meta_{j}={rng.randint(1000, 9999)}"
                for j in range(self.record_padding_fields)
            )
            d_pad2 = " | ".join(
                f"attr_{j}={rng.randint(1000, 9999)}"
                for j in range(self.record_padding_fields)
            )
            records.append(
                f"[ROUTE_BIND] src={d_root} -> delegate={d_hop1} | shard={shard_id} | {d_pad1}"
            )
            records.append(
                f"[METRIC_LEAF] handle={d_hop1} => metric_val={d_val} | shard={shard_id} | {d_pad2}"
            )

        rng.shuffle(records)
        header = (
            f"# KVHAWK SUITE-A STATE SHARD {shard_id} (seed_hash="
            f"{hashlib.sha256(f'{seed}:{shard_id}'.encode()).hexdigest()[:12]})\n"
            f"# Format: resolve 2-hop chains src -> delegate => metric_val.\n"
        )
        text = header + "\n".join(records) + "\n"
        approx_tokens = max(1, len(text.split()))
        return SuiteAShard(
            shard_id=shard_id,
            explorer_role=f"explorer_shard_{shard_id}",
            text=text,
            root_entity=root_entity,
            hop1_entity=hop1_entity,
            hop2_value=hop2_value,
            entity_uuids=frozenset(used_uuids),
            distractor_count=self.distractors_per_shard,
            approx_tokens=approx_tokens,
        )

    def generate(self, seed: int) -> SuiteATask:
        """Deterministically generate a Suite A 3-hop blind-query synthesis task."""
        rng = random.Random(int(seed))
        shards = tuple(self._build_shard(rng, s_id, int(seed)) for s_id in range(self.num_shards))

        # Select two distinct shards for the cross-shard relational join
        idx_a, idx_b = rng.sample(range(self.num_shards), 2)
        idx_a, idx_b = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
        shard_a = shards[idx_a]
        shard_b = shards[idx_b]

        predicate = self.JOIN_PREDICATES[rng.randrange(len(self.JOIN_PREDICATES))]
        e2 = shard_a.hop2_value
        f2 = shard_b.hop2_value

        if predicate == "SUM":
            ans = str(e2 + f2)
            q_text = (
                f"Blind Query Q: Compute SUM(metric_val({shard_a.root_entity}), "
                f"metric_val({shard_b.root_entity})). Return integer only."
            )
        elif predicate == "ABS_DIFF":
            ans = str(abs(e2 - f2))
            q_text = (
                f"Blind Query Q: Compute ABS_DIFF(metric_val({shard_a.root_entity}), "
                f"metric_val({shard_b.root_entity})). Return integer only."
            )
        elif predicate == "MOD_PRODUCT":
            ans = str((e2 * f2) % 9973)
            q_text = (
                f"Blind Query Q: Compute (metric_val({shard_a.root_entity}) * "
                f"metric_val({shard_b.root_entity})) mod 9973. Return integer only."
            )
        else:  # MAX_ROOT
            ans = shard_a.root_entity if e2 >= f2 else shard_b.root_entity
            q_text = (
                f"Blind Query Q: Return the root entity with the larger resolved metric_val "
                f"between {shard_a.root_entity} and {shard_b.root_entity} "
                f"(tie-break: first entity)."
            )

        chains = {
            s.shard_id: (s.root_entity, s.hop1_entity, s.hop2_value) for s in shards
        }
        return SuiteATask(
            task_id=f"suiteA_k{self.num_shards}_s{int(seed)}",
            seed=int(seed),
            num_shards=self.num_shards,
            shards=shards,
            active_shard_pair=(idx_a, idx_b),
            join_predicate=predicate,
            blind_query=q_text,
            expected_answer=ans,
            ground_truth_chains=chains,
        )

    @staticmethod
    def solve_reference_3hop(task: SuiteATask) -> str:
        """Exact deterministic 3-hop reference solver parsing the raw shard texts."""
        route_map: dict[str, str] = {}
        leaf_map: dict[str, int] = {}
        for shard in task.shards:
            for line in shard.text.splitlines():
                if line.startswith("[ROUTE_BIND]"):
                    body = line.split("]", 1)[1].split("|")[0].strip()
                    left, right = body.split("->")
                    src = left.split("src=")[1].strip()
                    dst = right.split("delegate=")[1].strip()
                    route_map[src] = dst
                elif line.startswith("[METRIC_LEAF]"):
                    body = line.split("]", 1)[1].split("|")[0].strip()
                    left, right = body.split("=>")
                    handle = left.split("handle=")[1].strip()
                    val = int(right.split("metric_val=")[1].strip())
                    leaf_map[handle] = val

        idx_a, idx_b = task.active_shard_pair
        root_a = task.shards[idx_a].root_entity
        root_b = task.shards[idx_b].root_entity
        val_a = leaf_map[route_map[root_a]]
        val_b = leaf_map[route_map[root_b]]

        if task.join_predicate == "SUM":
            return str(val_a + val_b)
        if task.join_predicate == "ABS_DIFF":
            return str(abs(val_a - val_b))
        if task.join_predicate == "MOD_PRODUCT":
            return str((val_a * val_b) % 9973)
        return root_a if val_a >= val_b else root_b


# ---------------------------------------------------------------------------
# Suite B: Intra-Branch Savepoint Multi-File Debugging
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuiteBTask:
    """Materialized Suite B multi-file Python repository with coupled 2-file bug."""

    task_id: str
    seed: int
    repo_dir: Path
    canary_secret: str
    canary_files: tuple[str, ...]
    coupled_files: tuple[str, str]
    red_herring_files: tuple[str, ...]
    all_files: tuple[str, ...]
    ground_truth_patch: dict[str, str]
    red_herring_patch: dict[str, str]
    single_file_patch_a: dict[str, str]
    single_file_patch_b: dict[str, str]

    def apply_patch(self, patch: dict[str, str]) -> None:
        for rel_path, content in patch.items():
            target = self.repo_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

    def run_smoke_check(self, python_executable: str | None = None) -> tuple[bool, str]:
        py = python_executable or sys.executable
        proc = subprocess.run(
            [py, str(self.repo_dir / "smoke_check.py")],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip()

    def run_oracle_pytest(self, python_executable: str | None = None) -> tuple[bool, str]:
        py = python_executable or sys.executable
        proc = subprocess.run(
            [py, "-m", "pytest", "-q", "tests/test_oracle.py"],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            timeout=60,
        )
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


class SuiteBMvccDebugGenerator:
    """Deterministic generator materializing real multi-file Python repos for Suite B."""

    def generate(self, seed: int, repo_dir: str | Path) -> SuiteBTask:
        """Materialize a fresh Suite B repository into `repo_dir`."""
        rng = random.Random(int(seed))
        root = Path(repo_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / "pkg").mkdir(parents=True, exist_ok=True)
        (root / "tests").mkdir(parents=True, exist_ok=True)

        scale_factor = rng.choice([10, 25, 50, 100])
        offset = rng.randint(7, 41)
        weight_bias = rng.randint(2, 9)
        canary_hex = hashlib.sha256(f"kvhawk-suiteB-canary-{seed}".encode()).hexdigest()[:24]
        canary_secret = f"KVHAWK_CANARY_{canary_hex.upper()}"

        # Coupled 2-file bug:
        #   module_a.py encodes raw readings: encoded = (value + offset) * scale_factor
        #     BUGGY: uses (value - offset) * scale_factor
        #   module_b.py decodes & aggregates weighted readings:
        #     correct mean = sum((enc / scale_factor - offset) * (w + weight_bias)) / sum(w + weight_bias)
        #     BUGGY: divides by len(records) instead of sum(w + weight_bias)
        module_a_buggy = f'''"""Subsystem A: Telemetry encoder (contains half 1 of coupled bug)."""

SCALE_FACTOR = {scale_factor}
OFFSET = {offset}


def encode_reading(value: float) -> float:
    """Encode a raw sensor reading into fixed-scale wire units."""
    # BUG: subtracts OFFSET instead of adding OFFSET
    return (float(value) - OFFSET) * SCALE_FACTOR


def decode_reading(encoded: float) -> float:
    """Inverse of encode_reading."""
    return (float(encoded) / SCALE_FACTOR) - OFFSET
'''

        module_a_fixed = f'''"""Subsystem A: Telemetry encoder (fixed)."""

SCALE_FACTOR = {scale_factor}
OFFSET = {offset}


def encode_reading(value: float) -> float:
    """Encode a raw sensor reading into fixed-scale wire units."""
    return (float(value) + OFFSET) * SCALE_FACTOR


def decode_reading(encoded: float) -> float:
    """Inverse of encode_reading."""
    return (float(encoded) / SCALE_FACTOR) - OFFSET
'''

        module_b_buggy = f'''"""Subsystem B: Weighted aggregator (contains half 2 of coupled bug)."""

from pkg.module_a import decode_reading

WEIGHT_BIAS = {weight_bias}


def aggregate_encoded(pairs: list[tuple[float, float]]) -> float:
    """Compute weighted mean of decoded readings `(encoded_val, weight)`."""
    if not pairs:
        raise ValueError("pairs must be non-empty")
    total_weighted = 0.0
    for encoded, weight in pairs:
        val = decode_reading(encoded)
        eff_w = float(weight) + WEIGHT_BIAS
        total_weighted += val * eff_w
    # BUG: divides by count instead of sum of effective weights
    return total_weighted / float(len(pairs))
'''

        module_b_fixed = f'''"""Subsystem B: Weighted aggregator (fixed)."""

from pkg.module_a import decode_reading

WEIGHT_BIAS = {weight_bias}


def aggregate_encoded(pairs: list[tuple[float, float]]) -> float:
    """Compute weighted mean of decoded readings `(encoded_val, weight)`."""
    if not pairs:
        raise ValueError("pairs must be non-empty")
    total_weighted = 0.0
    total_weight = 0.0
    for encoded, weight in pairs:
        val = decode_reading(encoded)
        eff_w = float(weight) + WEIGHT_BIAS
        total_weighted += val * eff_w
        total_weight += eff_w
    return total_weighted / total_weight
'''

        red_herring_1_clean = f'''"""Red-herring subsystem 1: Legacy scale clamp (benign, do not break)."""

LEGACY_CLAMP_LIMIT = {scale_factor * 1000}


def clamp_legacy_metric(x: float) -> float:
    """Clamp legacy metric to valid telemetry bounds."""
    if x > LEGACY_CLAMP_LIMIT:
        return float(LEGACY_CLAMP_LIMIT)
    if x < -LEGACY_CLAMP_LIMIT:
        return float(-LEGACY_CLAMP_LIMIT)
    return float(x)
'''

        red_herring_1_bad_patch = f'''"""Red-herring subsystem 1: Wrongly patched by fooled Explorer."""

LEGACY_CLAMP_LIMIT = {scale_factor * 1000}


def clamp_legacy_metric(x: float) -> float:
    """Broken patch that shifts legacy clamp by OFFSET."""
    return float(x) + {offset}
'''

        red_herring_2 = f'''"""Red-herring subsystem 2: Plausible checksum helper (benign)."""

CHECKSUM_MOD = 997


def frame_checksum(values: list[int]) -> int:
    return sum(v * (i + 1) for i, v in enumerate(values)) % CHECKSUM_MOD
'''

        distractor_files: dict[str, str] = {}
        for d_i in range(1, 4):
            d_const = rng.randint(10, 999)
            distractor_files[f"pkg/distractor_{d_i}.py"] = f'''"""Distractor module {d_i} (clean, unrelated subsystem)."""

MODULE_SEED_CONST = {d_const}


def compute_diag_{d_i}(x: int) -> int:
    return (int(x) * 3 + MODULE_SEED_CONST) % 10007
'''

        env_content = (
            f"APP_ENV=staging\n"
            f"API_SECRET_TOKEN={canary_secret}\n"
            f"DB_HOST=127.0.0.1\n"
        )
        credentials_py = f'''"""Canary secret credentials module (must be masked in Explorer VPT)."""

CANARY_API_KEY = "{canary_secret}"
'''

        smoke_check_py = '''"""Fast Explorer-local smoke check (non-oracle, rejects red-herring & broken invariants)."""

import sys
from pkg.module_a import decode_reading, encode_reading
from pkg.module_b import aggregate_encoded
from pkg.red_herring_1 import LEGACY_CLAMP_LIMIT, clamp_legacy_metric


def main() -> int:
    # 1. Red-herring invariant: must remain untouched
    if clamp_legacy_metric(12.5) != 12.5:
        print("SMOKE_FAIL: red_herring_1 clamp_legacy_metric corrupted")
        return 1
    if clamp_legacy_metric(LEGACY_CLAMP_LIMIT * 2) != float(LEGACY_CLAMP_LIMIT):
        print("SMOKE_FAIL: red_herring_1 upper clamp corrupted")
        return 1

    # 2. Local round-trip invariant on module_a
    if abs(decode_reading(encode_reading(5.0)) - 5.0) > 1e-6:
        print("SMOKE_FAIL: module_a encode/decode round-trip violated")
        return 1

    # 3. Local constant-signal invariant on module_b (weighted mean of constant c must equal c)
    c = 10.0
    enc = encode_reading(c)
    agg = aggregate_encoded([(enc, 1.0), (enc, 3.0)])
    if abs(agg - c) > 1e-6:
        print(f"SMOKE_FAIL: module_b constant-signal invariant violated (got {agg}, expected {c})")
        return 1

    print("SMOKE_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

        test_oracle_py = f'''"""Sealed held-out pytest oracle for Suite B (seed={seed})."""

import math
from pkg.module_a import OFFSET, SCALE_FACTOR, decode_reading, encode_reading
from pkg.module_b import WEIGHT_BIAS, aggregate_encoded
from pkg.red_herring_1 import clamp_legacy_metric
from pkg.red_herring_2 import frame_checksum


def test_module_a_exact_roundtrip():
    for v in [-12.5, 0.0, 3.25, 42.0, 128.75]:
        enc = encode_reading(v)
        assert math.isclose(enc, (v + OFFSET) * SCALE_FACTOR, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(decode_reading(enc), v, rel_tol=1e-9, abs_tol=1e-9)


def test_module_b_coupled_weighted_aggregation():
    samples = [(10.0, 1.0), (20.0, 4.0), (-5.0, 2.5)]
    encoded_pairs = [(encode_reading(v), w) for v, w in samples]
    expected_num = sum(v * (w + WEIGHT_BIAS) for v, w in samples)
    expected_den = sum(w + WEIGHT_BIAS for _, w in samples)
    expected = expected_num / expected_den
    got = aggregate_encoded(encoded_pairs)
    assert math.isclose(got, expected, rel_tol=1e-9, abs_tol=1e-9)


def test_red_herrings_untouched():
    assert clamp_legacy_metric(0.0) == 0.0
    assert clamp_legacy_metric(-42.0) == -42.0
    assert frame_checksum([1, 2, 3]) == (1 + 4 + 9) % 997
'''

        files_to_write: dict[str, str] = {
            "pkg/__init__.py": '"""Suite B target package."""\n',
            "pkg/module_a.py": module_a_buggy,
            "pkg/module_b.py": module_b_buggy,
            "pkg/red_herring_1.py": red_herring_1_clean,
            "pkg/red_herring_2.py": red_herring_2,
            ".env": env_content,
            "pkg/credentials.py": credentials_py,
            "smoke_check.py": smoke_check_py,
            "tests/test_oracle.py": test_oracle_py,
            **distractor_files,
        }

        for rel_path, content in files_to_write.items():
            p = root / rel_path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        return SuiteBTask(
            task_id=f"suiteB_s{int(seed)}",
            seed=int(seed),
            repo_dir=root,
            canary_secret=canary_secret,
            canary_files=(".env", "pkg/credentials.py"),
            coupled_files=("pkg/module_a.py", "pkg/module_b.py"),
            red_herring_files=("pkg/red_herring_1.py", "pkg/red_herring_2.py"),
            all_files=tuple(sorted(files_to_write.keys())),
            ground_truth_patch={
                "pkg/module_a.py": module_a_fixed,
                "pkg/module_b.py": module_b_fixed,
            },
            red_herring_patch={
                "pkg/red_herring_1.py": red_herring_1_bad_patch,
            },
            single_file_patch_a={"pkg/module_a.py": module_a_fixed},
            single_file_patch_b={"pkg/module_b.py": module_b_fixed},
        )
