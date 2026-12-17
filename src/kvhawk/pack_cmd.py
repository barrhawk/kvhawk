"""Token-budgeted, `.kvhawkignore`-aware, secret-scrubbed repository packer (`kvhawk pack`)."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .ast_skeleton import estimate_tokens, format_tier2_outline, skeletonize_source
from .firewall import IgnoreFirewall
from .secret_scrubber import scrub_secrets

_MAX_FILE_BYTES = 1024 * 1024


def copy_to_clipboard(text: str) -> tuple[bool, str | None, str]:
    """Copy `text` to system clipboard via wl-copy/xclip/pbcopy/clip with graceful fallback."""
    candidates = (
        ["wl-copy"],
        ["xclip", "-selection", "clipboard"],
        ["pbcopy"],
        ["clip"],
    )
    for cmd in candidates:
        exe = shutil.which(cmd[0])
        if not exe:
            continue
        try:
            subprocess.run(
                [exe, *cmd[1:]],
                input=text.encode("utf-8"),
                timeout=3,
                check=True,
                capture_output=True,
            )
            return True, cmd[0], f"Copied to clipboard via {cmd[0]}."
        except Exception:
            continue
    return (
        False,
        None,
        "Clipboard unavailable (no working wl-copy, xclip, pbcopy, or clip found); packed context was not copied.",
    )


def _priority_sort_key(rel_path: str) -> tuple[int, str]:
    low = rel_path.lower()
    if low in ("readme.md", "pyproject.toml", "package.json", "cargo.toml", "go.mod"):
        return (0, rel_path)
    if low.startswith(("docs/", "doc/")) or low.endswith(".md"):
        return (1, rel_path)
    if low.startswith(("tests/", "test/", "__tests__/")):
        return (3, rel_path)
    return (2, rel_path)


def _collect_pack_files(root_p: Path) -> list[tuple[str, str]]:
    fw = IgnoreFirewall(root_p, block_secrets=True)
    items: list[tuple[str, str]] = []
    for cur_dir, dirnames, filenames in os.walk(root_p):
        cur_p = Path(cur_dir)
        rel_dir = cur_p.relative_to(root_p).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            rel_sub = f"{rel_dir}/{d}" if rel_dir else d
            skip, _ = fw.should_skip(rel_sub, is_dir=True)
            if not skip:
                kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            rel_file = f"{rel_dir}/{fname}" if rel_dir else fname
            skip, _ = fw.should_skip(rel_file, is_dir=False)
            if skip:
                continue
            fpath = cur_p / fname
            try:
                if fpath.stat().st_size > _MAX_FILE_BYTES:
                    continue
                raw = fpath.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:4096]:
                continue
            items.append((rel_file, raw.decode("utf-8", errors="replace")))
    items.sort(key=lambda kv: _priority_sort_key(kv[0]))
    return items


def pack_repository(
    path: str | Path = ".",
    *,
    max_tokens: int = 16000,
    detail: str = "skeleton",
    out_path: str | Path | None = None,
    copy: bool = False,
    scrub: bool = True,
) -> dict[str, Any]:
    """Pack repository context into a token-budgeted, secret-scrubbed prompt bundle."""
    eff_detail = str(detail or "skeleton").strip().lower()
    if eff_detail not in ("skeleton", "focused", "full"):
        raise ValueError(f"Unsupported detail={detail!r}; expected skeleton|focused|full")
    budget = max(64, int(max_tokens))

    root_p = Path(path).expanduser().resolve()
    if not root_p.exists():
        raise FileNotFoundError(f"Pack target does not exist: {path}")

    if root_p.is_file():
        files = [(root_p.name, root_p.read_text(encoding="utf-8", errors="replace"))]
    else:
        files = _collect_pack_files(root_p)

    sections: list[str] = []
    included_files: list[str] = []
    outline_files: list[str] = []
    all_findings: list[dict[str, Any]] = []
    raw_tokens_total = 0
    used_tokens = 0
    truncated = False

    header = f"# KVHawk Context Pack ({root_p.name}, detail={eff_detail}, max_tokens={budget})\n"
    used_tokens += estimate_tokens(header)
    sections.append(header)

    for rel_path, raw_src in files:
        cleaned_src, findings = scrub_secrets(raw_src, enabled=scrub)
        for f in findings:
            all_findings.append({"path": rel_path, **f})
        raw_tok = estimate_tokens(cleaned_src)
        raw_tokens_total += raw_tok

        packed_info = skeletonize_source(rel_path, cleaned_src, detail=eff_detail)
        block_body = str(packed_info.get("text") or "").rstrip("\n")
        block = f"\n=== FILE: {rel_path} ===\n{block_body}\n"
        block_tok = estimate_tokens(block)

        if used_tokens + block_tok <= budget:
            sections.append(block)
            used_tokens += block_tok
            included_files.append(rel_path)
            continue

        # Progressive budget fallback: try skeleton, then 1-line outline
        placed = False
        if eff_detail != "skeleton":
            sk_info = skeletonize_source(rel_path, cleaned_src, detail="skeleton")
            sk_body = str(sk_info.get("text") or "").rstrip("\n")
            sk_block = f"\n=== FILE: {rel_path} (skeleton) ===\n{sk_body}\n"
            sk_tok = estimate_tokens(sk_block)
            if used_tokens + sk_tok <= budget:
                sections.append(sk_block)
                used_tokens += sk_tok
                included_files.append(rel_path)
                placed = True

        if not placed:
            outline = format_tier2_outline(rel_path, cleaned_src)
            out_line = f"\n# OUTLINE: {outline}\n"
            out_tok = estimate_tokens(out_line)
            if used_tokens + out_tok <= budget:
                sections.append(out_line)
                used_tokens += out_tok
                outline_files.append(rel_path)
            else:
                truncated = True
                break

    packed_text = "".join(sections)
    tokens_packed = estimate_tokens(packed_text)
    tokens_saved = max(0, raw_tokens_total - tokens_packed)

    written_path: str | None = None
    if out_path is not None:
        out_p = Path(out_path).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(packed_text, encoding="utf-8")
        written_path = str(out_p)

    copied = False
    clipboard_tool: str | None = None
    clipboard_message = ""
    if copy:
        copied, clipboard_tool, clipboard_message = copy_to_clipboard(packed_text)

    return {
        "ok": True,
        "root": str(root_p),
        "detail": eff_detail,
        "max_tokens": budget,
        "scrub_secrets": bool(scrub),
        "files_total": len(files),
        "files_included": len(included_files),
        "files_outlined": len(outline_files),
        "included_paths": included_files,
        "truncated": truncated,
        "tokens_raw": raw_tokens_total,
        "tokens_packed": tokens_packed,
        "tokens_saved": tokens_saved,
        "secrets_redacted": len(all_findings),
        "findings": all_findings,
        "out_path": written_path,
        "copied": copied,
        "clipboard_tool": clipboard_tool,
        "clipboard_message": clipboard_message,
        "text": packed_text,
    }
