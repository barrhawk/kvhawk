"""KVHawk v0.8.4 — Stage 1: Zero-Training Grammar-Constrained AST Pointer Opcodes.

Implements:
  - `MountedASTBlock` & `MountedASTRegistry`: registers semantic AST blocks from
    mounted `.kvimage` headers (`# @[blk=b_04 lines=1..42 sym=...]`) or source files
    with exact byte, line, and token intervals.
  - `PointerSpliceFSM`: pure-Python finite-state validator and parser for the 4
    AST-addressed edit opcodes:
      1. `<REPLACE blk=VALID_BLK Lstart-Lend>...</REPLACE>`
      2. `<SPLICE dst_blk=VALID_BLK pos=before|after:Lline src_blk=VALID_BLK Lsrc_start-Lsrc_end/>`
      3. `<INSERT blk=VALID_BLK pos=before|after:Lline>...</INSERT>`
      4. `<DELETE blk=VALID_BLK Lstart-Lend/>`
    Dynamically constrains `VALID_BLK` to mounted block IDs, `VALID_START` to
    `[1..N_lines]`, and `VALID_END` to `[start..N_lines]`, eliminating out-of-bounds
    and inverted ranges by construction.
  - `PointerSpliceLogitProcessor`: HuggingFace-compatible logits processor / mask
    applying `PointerSpliceFSM` during decode with zero overhead inside code bodies.
  - `apply_pointer_edits`: deterministic patch applier verified against real Python/TS files.

Zero-PyTorch Import Purity (`ZERO_TORCH_OK`):
  Pure Python stdlib (+ optional NumPy inside `mask_logits`). NEVER imports `torch`,
  `triton`, or `transformers` at module import time.
"""
from __future__ import annotations

import re
import threading
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

POINTER_SPLICE_SCHEMA: str = "kvhawk.pointer_splice/v1"

MOUNTED_HEADER_RE = re.compile(
    r"^\s*(?:#|//)\s*@\[blk=(?P<blk>[A-Za-z0-9_.\-]+)\s+"
    r"lines=(?P<start>\d+)\.\.(?P<end>\d+)"
    r"(?:\s+sym=(?P<sym>[^\]]+?))?\s*\]\s*$"
)

VALID_OPCODES: tuple[str, ...] = ("REPLACE", "SPLICE", "INSERT", "DELETE")


class PointerSpliceError(ValueError):
    """Base error for Stage 1 Pointer-Splice grammar or application failures."""


class PointerSpliceSyntaxError(PointerSpliceError):
    """Raised when pointer-splice opcode text violates the Stage 1 grammar."""


class PointerSpliceBoundsError(PointerSpliceError):
    """Raised when a block ID or line range violates mounted AST block bounds."""


@dataclass(frozen=True)
class MountedASTBlock:
    """A semantic AST block registered from a mounted `.kvimage` or source file."""

    block_id: str
    file_path: str
    symbol: str
    start_line: int  # 1-indexed inclusive in file
    end_line: int  # 1-indexed inclusive in file
    start_byte: int
    end_byte: int
    start_token: int
    end_token: int
    content: str
    kvimage_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.block_id or any(ch.isspace() for ch in self.block_id):
            raise ValueError(f"Invalid block_id: {self.block_id!r}")
        if self.start_line < 1 or self.end_line < self.start_line:
            raise ValueError(
                f"Invalid line interval [{self.start_line}..{self.end_line}] for {self.block_id}"
            )
        if self.start_byte < 0 or self.end_byte < self.start_byte:
            raise ValueError(
                f"Invalid byte interval [{self.start_byte}..{self.end_byte}] for {self.block_id}"
            )
        if self.start_token < 0 or self.end_token < self.start_token:
            raise ValueError(
                f"Invalid token interval [{self.start_token}..{self.end_token}] for {self.block_id}"
            )

    @property
    def lines(self) -> list[str]:
        """Lines of this block (without trailing newlines)."""
        if not self.content:
            return []
        return self.content.splitlines()

    @property
    def n_lines(self) -> int:
        """Number of 1-indexed addressable lines inside this block."""
        line_count = len(self.lines)
        span_count = self.end_line - self.start_line + 1
        return max(1, line_count if line_count > 0 else span_count)

    def header_tag(self, comment_prefix: str = "#") -> str:
        """Render canonical mounted `.kvimage` AST block header."""
        sym_part = f" sym={self.symbol}" if self.symbol else ""
        return f"{comment_prefix} @[blk={self.block_id} lines={self.start_line}..{self.end_line}{sym_part}]"

    def render_numbered(self, comment_prefix: str = "#") -> str:
        """Render block header + 1-indexed local line numbers for model context."""
        out = [self.header_tag(comment_prefix=comment_prefix)]
        for idx, line in enumerate(self.lines, start=1):
            out.append(f"L{idx}: {line}")
        return "\n".join(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "file_path": self.file_path,
            "symbol": self.symbol,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "n_lines": self.n_lines,
            "start_byte": self.start_byte,
            "end_byte": self.end_byte,
            "start_token": self.start_token,
            "end_token": self.end_token,
            "kvimage_sha256": self.kvimage_sha256,
        }


class MountedASTRegistry:
    """Registry of mounted `.kvimage` AST blocks with exact byte, line, and token intervals."""

    def __init__(self) -> None:
        self._blocks: dict[str, MountedASTBlock] = {}
        self._file_sources: dict[str, str] = {}
        self._file_blocks: dict[str, list[str]] = {}

    def register_block(self, block: MountedASTBlock) -> None:
        """Register a single `MountedASTBlock`."""
        self._blocks[block.block_id] = block
        self._file_blocks.setdefault(block.file_path, [])
        if block.block_id not in self._file_blocks[block.file_path]:
            self._file_blocks[block.file_path].append(block.block_id)

    def register_file_source(self, file_path: str, source: str) -> None:
        """Store the canonical full file text backing one or more registered blocks."""
        self._file_sources[file_path] = source

    def get_block(self, block_id: str) -> MountedASTBlock:
        if block_id not in self._blocks:
            raise PointerSpliceBoundsError(f"Unknown mounted block_id={block_id!r}")
        return self._blocks[block_id]

    def has_block(self, block_id: str) -> bool:
        return block_id in self._blocks

    def valid_block_ids(self) -> tuple[str, ...]:
        return tuple(self._blocks.keys())

    def block_line_count(self, block_id: str) -> int:
        return self.get_block(block_id).n_lines

    def file_source(self, file_path: str) -> str | None:
        return self._file_sources.get(file_path)

    def blocks_for_file(self, file_path: str) -> list[MountedASTBlock]:
        return [self._blocks[bid] for bid in self._file_blocks.get(file_path, ())]

    def all_blocks(self) -> list[MountedASTBlock]:
        return list(self._blocks.values())

    @staticmethod
    def parse_mounted_header(line: str) -> dict[str, Any] | None:
        """Parse `# @[blk=b_04 lines=1..42 sym=foo.bar]` into metadata dict."""
        m = MOUNTED_HEADER_RE.match(line)
        if not m:
            return None
        return {
            "block_id": m.group("blk"),
            "start_line": int(m.group("start")),
            "end_line": int(m.group("end")),
            "symbol": (m.group("sym") or "").strip(),
        }

    def register_from_mounted_text(
        self,
        mounted_text: str,
        *,
        file_path: str = "<mounted>",
        token_counter: Callable[[str], int] | None = None,
        kvimage_sha256: str = "",
    ) -> list[MountedASTBlock]:
        """Parse a mounted `.kvimage` prompt containing `# @[blk=... lines=... sym=...]` headers."""
        lines = mounted_text.splitlines(keepends=True)
        registered: list[MountedASTBlock] = []
        cur_meta: dict[str, Any] | None = None
        cur_lines: list[str] = []
        cur_start_byte = 0
        byte_cursor = 0
        tok_cursor = 0

        def _count_toks(text: str) -> int:
            if token_counter is not None:
                return max(0, int(token_counter(text)))
            return len(text.split())

        def _flush(end_byte: int) -> None:
            nonlocal tok_cursor
            if cur_meta is None:
                return
            body = "".join(cur_lines).rstrip("\n")
            n_toks = _count_toks(body)
            blk = MountedASTBlock(
                block_id=cur_meta["block_id"],
                file_path=file_path,
                symbol=cur_meta["symbol"],
                start_line=cur_meta["start_line"],
                end_line=cur_meta["end_line"],
                start_byte=cur_start_byte,
                end_byte=max(cur_start_byte, end_byte),
                start_token=tok_cursor,
                end_token=tok_cursor + n_toks,
                content=body,
                kvimage_sha256=kvimage_sha256,
            )
            tok_cursor += n_toks
            self.register_block(blk)
            registered.append(blk)

        for raw_line in lines:
            hdr = self.parse_mounted_header(raw_line)
            if hdr is not None:
                _flush(byte_cursor)
                cur_meta = hdr
                cur_lines = []
                cur_start_byte = byte_cursor + len(raw_line.encode("utf-8"))
            else:
                if cur_meta is not None:
                    cur_lines.append(raw_line)
            byte_cursor += len(raw_line.encode("utf-8"))

        _flush(byte_cursor)
        return registered

    def register_from_source(
        self,
        file_path: str,
        source: str,
        *,
        block_prefix: str = "b_",
        start_index: int = 0,
        max_block_lines: int = 80,
        token_counter: Callable[[str], int] | None = None,
        kvimage_sha256: str = "",
        single_block: bool = False,
    ) -> list[MountedASTBlock]:
        """Chunk a source file into semantic AST blocks (using `ast_chunker` when available) and register them."""
        self.register_file_source(file_path, source)
        raw_lines = source.splitlines(keepends=True)
        total_lines = len(raw_lines)
        if total_lines == 0:
            blk = MountedASTBlock(
                block_id=f"{block_prefix}{start_index:02d}",
                file_path=file_path,
                symbol=file_path,
                start_line=1,
                end_line=1,
                start_byte=0,
                end_byte=0,
                start_token=0,
                end_token=0,
                content="",
                kvimage_sha256=kvimage_sha256,
            )
            self.register_block(blk)
            return [blk]

        # Precompute 1-indexed line byte offsets
        line_byte_starts: list[int] = [0]
        for ln in raw_lines:
            line_byte_starts.append(line_byte_starts[-1] + len(ln.encode("utf-8")))

        def _count_toks(text: str) -> int:
            if token_counter is not None:
                return max(0, int(token_counter(text)))
            return len(text.split())

        spans: list[tuple[int, int, str]] = []
        if single_block or total_lines <= max_block_lines:
            spans = [(1, total_lines, file_path)]
        else:
            # Try semantic AST chunking via kvhawk.ast_chunker (zero-PyTorch)
            try:
                from .ast_chunker import chunk_file_ast

                chunks = chunk_file_ast(file_path, source, max_lines=max_block_lines)
                if chunks:
                    covered = 0
                    for ch in chunks:
                        s_ln = max(1, int(getattr(ch, "start_line", 1)))
                        e_ln = min(total_lines, max(s_ln, int(getattr(ch, "end_line", s_ln))))
                        sym = str(getattr(ch, "symbol", "") or getattr(ch, "name", "") or file_path)
                        if s_ln > covered + 1:
                            spans.append((covered + 1, s_ln - 1, f"{file_path}:gap"))
                        if e_ln >= covered + 1:
                            s_clamped = max(s_ln, covered + 1)
                            spans.append((s_clamped, e_ln, sym))
                            covered = e_ln
                    if covered < total_lines:
                        spans.append((covered + 1, total_lines, f"{file_path}:tail"))
            except Exception:
                spans = []

            if not spans:
                # Deterministic line-window fallback
                cur = 1
                while cur <= total_lines:
                    end = min(total_lines, cur + max_block_lines - 1)
                    spans.append((cur, end, f"{file_path}:L{cur}-{end}"))
                    cur = end + 1

        registered: list[MountedASTBlock] = []
        tok_cursor = 0
        for idx, (s_ln, e_ln, sym) in enumerate(spans):
            blk_id = f"{block_prefix}{start_index + idx:02d}"
            content = "".join(raw_lines[s_ln - 1 : e_ln]).rstrip("\n")
            n_toks = _count_toks(content)
            blk = MountedASTBlock(
                block_id=blk_id,
                file_path=file_path,
                symbol=sym,
                start_line=s_ln,
                end_line=e_ln,
                start_byte=line_byte_starts[s_ln - 1],
                end_byte=line_byte_starts[e_ln],
                start_token=tok_cursor,
                end_token=tok_cursor + n_toks,
                content=content,
                kvimage_sha256=kvimage_sha256,
            )
            tok_cursor += n_toks
            self.register_block(blk)
            registered.append(blk)

        return registered

    def render_mounted_prompt(self, comment_prefix: str = "#") -> str:
        """Render all registered blocks with canonical headers and 1-indexed line prefixes."""
        return "\n\n".join(b.render_numbered(comment_prefix=comment_prefix) for b in self._blocks.values())


@dataclass(frozen=True)
class PointerEditOp:
    """A validated Stage 1 AST pointer-splice edit opcode."""

    op_type: str  # "REPLACE" | "SPLICE" | "INSERT" | "DELETE"
    block_id: str  # target block (`blk` or `dst_blk`)
    start_line: int = 1  # 1-indexed local line inside `block_id` (or `pos` line for INSERT/SPLICE)
    end_line: int = 1  # 1-indexed local line inclusive (REPLACE/DELETE)
    position: str = ""  # "before" | "after" (INSERT/SPLICE)
    src_block_id: str = ""  # source block (SPLICE)
    src_start_line: int = 0  # 1-indexed local line in `src_block_id` (SPLICE)
    src_end_line: int = 0  # 1-indexed local line inclusive in `src_block_id` (SPLICE)
    body: str = ""  # replacement / inserted payload (REPLACE/INSERT)

    def to_opcode_text(self) -> str:
        if self.op_type == "REPLACE":
            return f"<REPLACE blk={self.block_id} L{self.start_line}-L{self.end_line}>\n{self.body}\n</REPLACE>"
        if self.op_type == "DELETE":
            return f"<DELETE blk={self.block_id} L{self.start_line}-L{self.end_line}/>"
        if self.op_type == "INSERT":
            return f"<INSERT blk={self.block_id} pos={self.position}:L{self.start_line}>\n{self.body}\n</INSERT>"
        if self.op_type == "SPLICE":
            return (
                f"<SPLICE dst_blk={self.block_id} pos={self.position}:L{self.start_line} "
                f"src_blk={self.src_block_id} L{self.src_start_line}-L{self.src_end_line}/>"
            )
        raise PointerSpliceSyntaxError(f"Unknown op_type={self.op_type!r}")


def _is_valid_int_prefix(digits: str, lo: int, hi: int) -> bool:
    """Return True iff `digits` (no leading zeros) is a decimal prefix of some integer in `[lo, hi]`."""
    if lo > hi or hi < 1:
        return False
    if not digits:
        return True
    if not digits.isdigit() or digits.startswith("0"):
        return False
    p = int(digits)
    if lo <= p <= hi:
        return True
    if p > hi:
        return False
    # Check intervals [p * 10^k, (p + 1) * 10^k - 1] for overlap with [lo, hi]
    mul = 10
    while True:
        low_ext = p * mul
        if low_ext > hi:
            return False
        high_ext = (p + 1) * mul - 1
        if high_ext >= lo:
            return True
        mul *= 10


def _is_valid_str_prefix(prefix: str, candidates: Sequence[str]) -> bool:
    return any(c.startswith(prefix) for c in candidates)


def _match_literal(s: str, pos: int, literal: str) -> tuple[str, int]:
    """Match `literal` at `s[pos:]`.

    Returns:
      ("MATCH", pos + len(literal)) if full literal matched,
      ("PARTIAL", len(s)) if remaining `s[pos:]` is a strict prefix of `literal`,
      ("FAIL", pos) otherwise.
    """
    rem = s[pos:]
    if rem.startswith(literal):
        return "MATCH", pos + len(literal)
    if literal.startswith(rem):
        return "PARTIAL", len(s)
    return "FAIL", pos


def _scan_choice_until(
    s: str, pos: int, valid_choices: Sequence[str], delim: str
) -> tuple[str, int, str]:
    """Scan a token from `valid_choices` terminated by `delim`."""
    idx = s.find(delim, pos)
    if idx == -1:
        frag = s[pos:]
        if _is_valid_str_prefix(frag, valid_choices):
            return "PARTIAL", len(s), frag
        return "FAIL", pos, ""
    token = s[pos:idx]
    if token in valid_choices:
        return "MATCH", idx + len(delim), token
    return "FAIL", pos, ""


def _scan_bounded_int_until(
    s: str, pos: int, lo: int, hi: int, delim: str
) -> tuple[str, int, int]:
    """Scan a decimal integer in `[lo, hi]` terminated by `delim`."""
    idx = s.find(delim, pos)
    if idx == -1:
        frag = s[pos:]
        if _is_valid_int_prefix(frag, lo, hi):
            return "PARTIAL", len(s), 0
        return "FAIL", pos, 0
    num_s = s[pos:idx]
    if not num_s or not num_s.isdigit() or num_s.startswith("0"):
        return "FAIL", pos, 0
    val = int(num_s)
    if lo <= val <= hi:
        return "MATCH", idx + len(delim), val
    return "FAIL", pos, 0


class PointerSpliceFSM:
    """Zero-PyTorch finite-state validator & parser for Stage 1 AST Pointer Opcodes.

    Dynamically enforces:
      - `VALID_BLK` in `registry.valid_block_ids()`
      - `VALID_START` in `[1..N_lines(blk)]`
      - `VALID_END` in `[start..N_lines(blk)]` (eliminating OOB and inverted ranges!)
      - `pos` in `{"before", "after"}` and `Lline` in `[1..N_lines(blk)]`
    """

    def __init__(self, registry: MountedASTRegistry) -> None:
        self.registry = registry

    def _valid_blocks(self) -> tuple[str, ...]:
        return self.registry.valid_block_ids()

    def _inspect_prefix(self, text: str) -> tuple[bool, bool, bool, list[PointerEditOp]]:
        """Parse `text` incrementally.

        Returns `(is_valid_prefix, is_complete, in_free_body, parsed_ops)`.
        `in_free_body` is True when the cursor is inside `<REPLACE ...>BODY` or
        `<INSERT ...>BODY` where arbitrary code tokens are allowed.
        """
        valid_blocks = self._valid_blocks()
        ops: list[PointerEditOp] = []
        n = len(text)
        pos = 0

        while pos < n:
            # Skip inter-op whitespace
            while pos < n and text[pos] in (" ", "\t", "\r", "\n"):
                pos += 1
            if pos >= n:
                break

            if not valid_blocks:
                return False, False, False, ops

            if text[pos] != "<":
                return False, False, False, ops
            pos += 1
            if pos == n:
                return True, False, False, ops

            # Match opcode name followed by space
            op_choices = tuple(f"{op}" for op in VALID_OPCODES)
            st, pos, op_name = _scan_choice_until(text, pos, op_choices, " ")
            if st == "FAIL":
                return False, False, False, ops
            if st == "PARTIAL":
                return True, False, False, ops

            if op_name in ("REPLACE", "DELETE"):
                st, pos = _match_literal(text, pos, "blk=")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos, blk_id = _scan_choice_until(text, pos, valid_blocks, " ")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                n_lines = self.registry.block_line_count(blk_id)

                st, pos = _match_literal(text, pos, "L")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos, start_line = _scan_bounded_int_until(text, pos, 1, n_lines, "-")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos = _match_literal(text, pos, "L")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                end_delim = ">" if op_name == "REPLACE" else "/>"
                # Special handling for "/>" when text currently ends with "/"
                if op_name == "DELETE":
                    slash_idx = text.find("/", pos)
                    if slash_idx == -1:
                        frag = text[pos:]
                        if _is_valid_int_prefix(frag, start_line, n_lines):
                            return True, False, False, ops
                        return False, False, False, ops
                    num_s = text[pos:slash_idx]
                    if not num_s or not num_s.isdigit() or num_s.startswith("0"):
                        return False, False, False, ops
                    end_line = int(num_s)
                    if not (start_line <= end_line <= n_lines):
                        return False, False, False, ops
                    pos = slash_idx
                    st, pos = _match_literal(text, pos, "/>")
                    if st == "FAIL":
                        return False, False, False, ops
                    if st == "PARTIAL":
                        return True, False, False, ops
                    ops.append(
                        PointerEditOp(
                            op_type="DELETE",
                            block_id=blk_id,
                            start_line=start_line,
                            end_line=end_line,
                        )
                    )
                else:
                    st, pos, end_line = _scan_bounded_int_until(
                        text, pos, start_line, n_lines, end_delim
                    )
                    if st == "FAIL":
                        return False, False, False, ops
                    if st == "PARTIAL":
                        return True, False, False, ops
                    close_tag = "</REPLACE>"
                    close_idx = text.find(close_tag, pos)
                    if close_idx == -1:
                        return True, False, True, ops
                    body = text[pos:close_idx]
                    pos = close_idx + len(close_tag)
                    ops.append(
                        PointerEditOp(
                            op_type="REPLACE",
                            block_id=blk_id,
                            start_line=start_line,
                            end_line=end_line,
                            body=_strip_single_boundary_newlines(body),
                        )
                    )

            elif op_name == "INSERT":
                st, pos = _match_literal(text, pos, "blk=")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos, blk_id = _scan_choice_until(text, pos, valid_blocks, " ")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                n_lines = self.registry.block_line_count(blk_id)

                st, pos = _match_literal(text, pos, "pos=")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos, pos_kind = _scan_choice_until(text, pos, ("before", "after"), ":")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos = _match_literal(text, pos, "L")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos, target_line = _scan_bounded_int_until(text, pos, 1, n_lines, ">")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                close_tag = "</INSERT>"
                close_idx = text.find(close_tag, pos)
                if close_idx == -1:
                    return True, False, True, ops
                body = text[pos:close_idx]
                pos = close_idx + len(close_tag)
                ops.append(
                    PointerEditOp(
                        op_type="INSERT",
                        block_id=blk_id,
                        start_line=target_line,
                        end_line=target_line,
                        position=pos_kind,
                        body=_strip_single_boundary_newlines(body),
                    )
                )

            elif op_name == "SPLICE":
                st, pos = _match_literal(text, pos, "dst_blk=")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos, dst_blk = _scan_choice_until(text, pos, valid_blocks, " ")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                dst_n_lines = self.registry.block_line_count(dst_blk)

                st, pos = _match_literal(text, pos, "pos=")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos, pos_kind = _scan_choice_until(text, pos, ("before", "after"), ":")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos = _match_literal(text, pos, "L")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos, dst_line = _scan_bounded_int_until(text, pos, 1, dst_n_lines, " ")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos = _match_literal(text, pos, "src_blk=")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos, src_blk = _scan_choice_until(text, pos, valid_blocks, " ")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                src_n_lines = self.registry.block_line_count(src_blk)

                st, pos = _match_literal(text, pos, "L")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos, src_start = _scan_bounded_int_until(text, pos, 1, src_n_lines, "-")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                st, pos = _match_literal(text, pos, "L")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops

                slash_idx = text.find("/", pos)
                if slash_idx == -1:
                    frag = text[pos:]
                    if _is_valid_int_prefix(frag, src_start, src_n_lines):
                        return True, False, False, ops
                    return False, False, False, ops
                num_s = text[pos:slash_idx]
                if not num_s or not num_s.isdigit() or num_s.startswith("0"):
                    return False, False, False, ops
                src_end = int(num_s)
                if not (src_start <= src_end <= src_n_lines):
                    return False, False, False, ops
                pos = slash_idx
                st, pos = _match_literal(text, pos, "/>")
                if st == "FAIL":
                    return False, False, False, ops
                if st == "PARTIAL":
                    return True, False, False, ops
                ops.append(
                    PointerEditOp(
                        op_type="SPLICE",
                        block_id=dst_blk,
                        start_line=dst_line,
                        end_line=dst_line,
                        position=pos_kind,
                        src_block_id=src_blk,
                        src_start_line=src_start,
                        src_end_line=src_end,
                    )
                )

        return True, len(ops) > 0, False, ops

    def validate_prefix(self, text: str) -> tuple[bool, bool]:
        """Return `(is_valid_prefix, is_complete_op_sequence)`."""
        ok, complete, _, _ = self._inspect_prefix(text)
        return ok, complete

    def in_free_body(self, text: str) -> bool:
        """Return True when `text` is inside a `<REPLACE>` or `<INSERT>` payload body."""
        ok, _, in_body, _ = self._inspect_prefix(text)
        return ok and in_body

    def parse_ops(self, text: str) -> list[PointerEditOp]:
        """Strictly parse and validate a complete opcode program against the mounted registry."""
        ok, complete, in_body, ops = self._inspect_prefix(text)
        if not ok:
            raise PointerSpliceSyntaxError(
                f"Invalid Stage 1 pointer-splice opcode or out-of-bounds reference in: {text[:160]!r}"
            )
        if in_body or not complete:
            raise PointerSpliceSyntaxError("Incomplete Stage 1 pointer-splice opcode sequence")
        return ops


def _strip_single_boundary_newlines(body: str) -> str:
    """Strip at most one leading and one trailing newline added for tag readability."""
    if body.startswith("\r\n"):
        body = body[2:]
    elif body.startswith("\n"):
        body = body[1:]
    if body.endswith("\r\n"):
        body = body[:-2]
    elif body.endswith("\n"):
        body = body[:-1]
    return body


_SPLICE_VOCAB_LOCK = threading.RLock()
_SPLICE_VOCAB_CACHE: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {}
_SPLICE_VOCAB_FINALIZERS: dict[tuple[int, int], weakref.finalize] = {}


def _evict_splice_vocab(key: tuple[int, int]) -> None:
    with _SPLICE_VOCAB_LOCK:
        _SPLICE_VOCAB_CACHE.pop(key, None)
        _SPLICE_VOCAB_FINALIZERS.pop(key, None)


def _get_header_vocab_pieces(
    tok: Any, v_sz: int, allowed_chars: frozenset[str]
) -> tuple[tuple[int, str], ...]:
    """Scan and cache vocab tokens composed exclusively of opcode-header characters."""
    key = (id(tok), int(v_sz))
    with _SPLICE_VOCAB_LOCK:
        cached = _SPLICE_VOCAB_CACHE.get(key)
        if cached is not None:
            return cached

        pieces: list[tuple[int, str]] = []
        eos_id = getattr(tok, "eos_token_id", None)
        pad_id = getattr(tok, "pad_token_id", None)
        bos_id = getattr(tok, "bos_token_id", None)

        get_vocab_fn = getattr(tok, "get_vocab", None)
        if callable(get_vocab_fn):
            try:
                vocab_map = get_vocab_fn()
                for raw_tok, tid_obj in vocab_map.items():
                    tid = int(tid_obj)
                    if tid < 0 or tid >= v_sz or tid in (pad_id, bos_id):
                        continue
                    if eos_id is not None and tid == eos_id:
                        pieces.append((tid, ""))
                        continue
                    s = (
                        str(raw_tok)
                        .replace("\u2581", " ")
                        .replace("\u0120", " ")
                        .replace("\u010a", "\n")
                    )
                    if s and all(c in allowed_chars for c in s):
                        pieces.append((tid, s))
            except Exception:
                pieces.clear()

        if not pieces:
            for tid in range(v_sz):
                if tid in (pad_id, bos_id):
                    continue
                if eos_id is not None and tid == eos_id:
                    pieces.append((tid, ""))
                    continue
                try:
                    s = str(tok.decode([tid], skip_special_tokens=False))
                except Exception:
                    s = ""
                if not s or "\ufffd" in s:
                    continue
                if all(c in allowed_chars for c in s):
                    pieces.append((tid, s))

        res = tuple(pieces)
        _SPLICE_VOCAB_CACHE[key] = res
        try:
            _SPLICE_VOCAB_FINALIZERS[key] = weakref.finalize(tok, _evict_splice_vocab, key)
        except TypeError:
            pass
        return res


class PointerSpliceLogitProcessor:
    """Zero-PyTorch logits processor enforcing Stage 1 AST pointer opcodes during decode.

    Compatible with both standalone `mask_logits(generated_ids, logits)` and HuggingFace
    `LogitsProcessor.__call__(input_ids, scores)` (with `prompt_len` tracking).
    """

    def __init__(
        self,
        tok: Any,
        registry: MountedASTRegistry,
        *,
        prompt_len: int = 0,
        vocab_size: int | None = None,
    ) -> None:
        self.tok = tok
        self.registry = registry
        self.fsm = PointerSpliceFSM(registry)
        self.prompt_len = max(0, int(prompt_len))
        self._explicit_vocab_size = int(vocab_size) if vocab_size is not None else None
        self._mask_cache: dict[tuple[str, int], list[int] | None] = {}
        # Build exact character alphabet for opcode headers
        base_chars = set("<>/-=: \n\r\t0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_.")
        for bid in registry.valid_block_ids():
            base_chars.update(bid)
        self._header_chars = frozenset(base_chars)

    def _decode_ids(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        try:
            return str(self.tok.decode(list(ids), skip_special_tokens=True))
        except Exception:
            out: list[str] = []
            for tid in ids:
                try:
                    out.append(str(self.tok.decode([int(tid)], skip_special_tokens=False)))
                except Exception:
                    pass
            return "".join(out)

    def allowed_token_ids(self, generated_ids: Sequence[int], v_sz: int) -> list[int] | None:
        """Return list of allowed token IDs, or `None` when inside a free-form code body."""
        prefix = self._decode_ids(generated_ids)
        key = (prefix, int(v_sz))
        if key in self._mask_cache:
            return self._mask_cache[key]

        ok, complete, in_body, _ = self.fsm._inspect_prefix(prefix)
        if in_body:
            # Free-form code payload inside <REPLACE>...</REPLACE> or <INSERT>...</INSERT>
            self._mask_cache[key] = None
            return None

        allowed: list[int] = []
        eos_id = getattr(self.tok, "eos_token_id", None)
        if complete and eos_id is not None and 0 <= int(eos_id) < v_sz:
            allowed.append(int(eos_id))

        if ok:
            for tid, piece in _get_header_vocab_pieces(self.tok, v_sz, self._header_chars):
                if not piece:
                    continue
                cand = prefix + piece
                cand_ok, _, _, _ = self.fsm._inspect_prefix(cand)
                if cand_ok:
                    allowed.append(tid)

        if not allowed and eos_id is not None and 0 <= int(eos_id) < v_sz:
            allowed = [int(eos_id)]

        self._mask_cache[key] = allowed
        return allowed

    def mask_logits(self, generated_ids: Sequence[int], logits: Any) -> Any:
        """Apply `-1e9` mask outside `PointerSpliceFSM` onto PyTorch or NumPy logits."""
        v_sz = self._explicit_vocab_size or int(logits.shape[-1])
        allowed = self.allowed_token_ids(generated_ids, v_sz)
        if allowed is None or not allowed:
            return logits
        if hasattr(logits, "new_full"):
            masked = logits.new_full(logits.shape, -1e9)
            import torch

            idx = torch.tensor(allowed, dtype=torch.long, device=logits.device)
            masked[..., idx] = logits[..., idx]
            return masked

        import numpy as np

        arr = np.asarray(logits, dtype=np.float32)
        masked = np.full(arr.shape, -1e9, dtype=arr.dtype)
        idx = np.asarray(allowed, dtype=np.int64)
        masked[..., idx] = arr[..., idx]
        return masked

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        """HuggingFace `LogitsProcessor`-compatible hook (batch size 1 or N)."""
        batch = int(input_ids.shape[0])
        if batch == 1:
            gen = input_ids[0, self.prompt_len :].tolist()
            return self.mask_logits(gen, scores)
        out = scores.clone() if hasattr(scores, "clone") else scores.copy()
        for b in range(batch):
            gen = input_ids[b, self.prompt_len :].tolist()
            out[b : b + 1] = self.mask_logits(gen, scores[b : b + 1])
        return out


def apply_pointer_edits(
    registry: MountedASTRegistry,
    edits: str | Sequence[PointerEditOp],
    *,
    file_sources: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Deterministically apply Stage 1 pointer-splice edits to mounted files/blocks.

    All `<SPLICE>` sources are read from the immutable pre-edit snapshot of `src_blk`.
    Multiple edits targeting the same file are applied bottom-up by global line number
    so earlier line offsets never shift later edits.

    Returns a mapping `{file_path: updated_source_text}` for every touched file.
    """
    fsm = PointerSpliceFSM(registry)
    ops = fsm.parse_ops(edits) if isinstance(edits, str) else list(edits)

    # Snapshot immutable block lines for <SPLICE>
    block_snapshots: dict[str, list[str]] = {
        b.block_id: list(b.lines) for b in registry.all_blocks()
    }

    # Group resolved file-level operations by file_path
    # Each resolved op: (sort_line, op_order, kind, g_start_0, g_end_0_excl, payload_lines)
    file_ops: dict[str, list[tuple[int, int, str, int, int, list[str]]]] = {}
    touched_files: dict[str, list[str]] = {}
    trailing_nl: dict[str, bool] = {}

    def _ensure_file_loaded(blk: MountedASTBlock) -> None:
        fp = blk.file_path
        if fp in touched_files:
            return
        src = None
        if file_sources is not None and fp in file_sources:
            src = file_sources[fp]
        else:
            src = registry.file_source(fp)
        if src is not None:
            touched_files[fp] = src.splitlines()
            trailing_nl[fp] = src.endswith("\n")
        else:
            # Reconstruct from registered blocks for this file ordered by start_line
            blks = sorted(registry.blocks_for_file(fp), key=lambda b: b.start_line)
            merged: list[str] = []
            for b in blks:
                merged.extend(b.lines)
            touched_files[fp] = merged
            trailing_nl[fp] = True

    for op_idx, op in enumerate(ops):
        dst_blk = registry.get_block(op.block_id)
        _ensure_file_loaded(dst_blk)
        n_local = dst_blk.n_lines
        if not (1 <= op.start_line <= n_local):
            raise PointerSpliceBoundsError(
                f"start_line={op.start_line} out of bounds [1..{n_local}] for {op.block_id}"
            )
        if op.op_type in ("REPLACE", "DELETE"):
            if not (op.start_line <= op.end_line <= n_local):
                raise PointerSpliceBoundsError(
                    f"end_line={op.end_line} out of bounds [{op.start_line}..{n_local}] for {op.block_id}"
                )

        # Convert 1-indexed local block line -> 0-indexed global file line
        g_start = (dst_blk.start_line - 1) + (op.start_line - 1)
        g_end_excl = (dst_blk.start_line - 1) + op.end_line

        if op.op_type == "REPLACE":
            payload = op.body.splitlines() if op.body != "" else []
            file_ops.setdefault(dst_blk.file_path, []).append(
                (g_start, op_idx, "REPLACE", g_start, g_end_excl, payload)
            )
        elif op.op_type == "DELETE":
            file_ops.setdefault(dst_blk.file_path, []).append(
                (g_start, op_idx, "DELETE", g_start, g_end_excl, [])
            )
        elif op.op_type == "INSERT":
            ins_pos = g_start if op.position == "before" else g_start + 1
            payload = op.body.splitlines() if op.body != "" else []
            file_ops.setdefault(dst_blk.file_path, []).append(
                (ins_pos, op_idx, "INSERT", ins_pos, ins_pos, payload)
            )
        elif op.op_type == "SPLICE":
            src_blk = registry.get_block(op.src_block_id)
            src_n = src_blk.n_lines
            if not (1 <= op.src_start_line <= op.src_end_line <= src_n):
                raise PointerSpliceBoundsError(
                    f"SPLICE src range L{op.src_start_line}-L{op.src_end_line} "
                    f"out of bounds [1..{src_n}] for {op.src_block_id}"
                )
            src_lines = block_snapshots[src_blk.block_id][
                op.src_start_line - 1 : op.src_end_line
            ]
            ins_pos = g_start if op.position == "before" else g_start + 1
            file_ops.setdefault(dst_blk.file_path, []).append(
                (ins_pos, op_idx, "SPLICE", ins_pos, ins_pos, list(src_lines))
            )
        else:
            raise PointerSpliceSyntaxError(f"Unsupported op_type={op.op_type!r}")

    updated: dict[str, str] = {}
    for fp, ops_list in file_ops.items():
        lines = list(touched_files[fp])
        # Apply bottom-up so earlier edits do not shift later line indices;
        # preserve reverse op_idx order for ties at the exact same insertion point.
        ops_list.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, _, g_s, g_e, payload in ops_list:
            g_s_clamped = max(0, min(len(lines), g_s))
            g_e_clamped = max(g_s_clamped, min(len(lines), g_e))
            lines[g_s_clamped:g_e_clamped] = payload
        text = "\n".join(lines)
        if trailing_nl.get(fp, False) and text and not text.endswith("\n"):
            text += "\n"
        updated[fp] = text

    return updated
