"""Flicker-free Rich Live TUI with non-blocking termios/select raw keyboard input."""

from __future__ import annotations

import os
import select
import sys
import time
from typing import Optional

try:  # POSIX-only; absent on Windows
    import termios
    import tty
except ImportError:  # pragma: no cover
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

try:  # Windows-only
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]

from rich.console import Console
from rich.live import Live

from .controller import KVTopController
from .protocol import KVStreamClient
from .renderer import render_frame


def _read_key_nonblocking(timeout: float = 0.04) -> Optional[str]:
    """Read a single key or ANSI arrow escape sequence without blocking."""
    if os.name == "nt" and msvcrt is not None:
        deadline = time.monotonic() + timeout
        while not msvcrt.kbhit():
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.005)
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            code = msvcrt.getwch()
            return {"H": "\x1b[A", "P": "\x1b[B", "M": "\x1b[C", "K": "\x1b[D"}.get(code, "")
        return ch
    fd = sys.stdin.fileno()
    rlist, _, _ = select.select([fd], [], [], timeout)
    if not rlist:
        return None
    ch = os.read(fd, 1).decode("utf-8", errors="ignore")
    if ch == "\x1b":
        # Check for ANSI escape sequence (\x1b[A, \x1b[B, \x1bOP, \x1b[11~)
        r2, _, _ = select.select([fd], [], [], 0.015)
        if r2:
            seq = os.read(fd, 4).decode("utf-8", errors="ignore")
            return ch + seq
    return ch


def handle_key(
    ctrl: KVTopController,
    key: str,
    remote_client: Optional[KVStreamClient] = None,
) -> bool:
    """Process one keypress. Returns False if user requested quit."""
    if key in ("q", "Q", "\x03"):
        return False

    # F1 (\x1bOP or \x1b[11~) or '?' toggles Master Cheatsheet
    if key in ("\x1bOP", "\x1b[11~", "?"):
        ctrl.toggle_overlay("cheatsheet")
        return True

    # Overlay-specific navigation
    if ctrl.active_overlay == "cheatsheet":
        if key == "\x1b":
            ctrl.active_overlay = None
        return True

    if ctrl.active_overlay == "demo_menu":
        items = ctrl.demo_menu_items()
        if key in ("d", "\x1b"):
            ctrl.active_overlay = None
        elif key in ("j", "\x1b[B") and items:
            ctrl.demo_menu_idx = (ctrl.demo_menu_idx + 1) % len(items)
        elif key in ("k", "\x1b[A") and items:
            ctrl.demo_menu_idx = (ctrl.demo_menu_idx - 1) % len(items)
        elif key in ("\r", "\n"):
            ctrl.load_demo_menu_selection()
        return True

    if ctrl.active_overlay == "cartridges":
        carts = ctrl.list_cartridges()
        if key in ("L", "\x1b"):
            ctrl.active_overlay = None
        elif key in ("j", "\x1b[B") and carts:
            ctrl.cartridge_menu_idx = (ctrl.cartridge_menu_idx + 1) % len(carts)
        elif key in ("k", "\x1b[A") and carts:
            ctrl.cartridge_menu_idx = (ctrl.cartridge_menu_idx - 1) % len(carts)
        elif key in ("\r", "\n") and carts:
            ctrl.mount_selected_cartridge()
        return True

    if ctrl.active_overlay == "workshop":
        if key in ("S", "\x1b"):
            ctrl.active_overlay = None
        elif key == "L":
            ctrl.active_overlay = "cartridges"
        return True

    if ctrl.active_overlay == "trends":
        if key in ("T", "\x1b"):
            ctrl.active_overlay = None
        return True

    if ctrl.active_overlay == "frame_delta":
        if key in ("D", "\x1b"):
            ctrl.active_overlay = None
        elif key == ".":
            ctrl.step_forward(loop=False)
        elif key == ",":
            ctrl.step_back()
        return True

    def _dispatch(cmd: dict) -> None:
        ctrl.apply_command(cmd)
        if remote_client is not None:
            try:
                remote_client.send_cmd(cmd)
            except Exception:
                pass

    if key == "m":
        ctrl.toggle_mode()
    elif key == " ":
        ctrl.toggle_freeze()
        if remote_client is not None:
            try:
                remote_client.send_cmd({"op": "FREEZE" if ctrl.frozen else "THAW"})
            except Exception:
                pass
    elif key in ("j", "\x1b[B"):
        ctrl.select_next_page()
    elif key in ("k", "\x1b[A"):
        ctrl.select_prev_page()
    elif key == "s":
        ctrl.cycle_sort()
    elif key == "\t":
        ctrl.cycle_client_filter()
    elif key == "p":
        _dispatch({"op": "PIN"})
    elif key == "e":
        _dispatch({"op": "EVICT"})
    elif key == "t":
        _dispatch({"op": "TAINT"})
    elif key == "n":
        _dispatch({"op": "MINT_KVNOT"})
    elif key == "b":
        _dispatch({"op": "BISECT"})
    elif key == "c":
        _dispatch({"op": "COMPACT"})
    elif key == "r":
        _dispatch({"op": "ROLLBACK"})
    elif key == "i":
        _dispatch({"op": "INJECT_BIAS", "delta": 2.0})
    elif key == "I":
        _dispatch({"op": "INJECT_TEMP", "temp": 0.7})
    elif key == "w":
        ctrl.cycle_quick_speculation()
    elif key in ("\r", "\n"):
        if ctrl.active_speculation is not None:
            ctrl.commit_speculation()
    elif key == "\x1b":
        if ctrl.active_speculation is not None:
            ctrl.discard_speculation()
    elif key == "a":
        ctrl.launch_agent_monitor()
    elif key == "B":
        ctrl.cycle_quick_breakpoint()
    elif key == "x":
        ctrl.export_fixture()
    elif key == "d":
        ctrl.toggle_overlay("demo_menu")
    elif key == "D":
        ctrl.toggle_overlay("frame_delta")
    elif key == "E":
        ctrl.export_snapshot_card()
    elif key == "L":
        ctrl.toggle_overlay("cartridges")
    elif key == "S":
        ctrl.run_live_workshop()
    elif key == "T":
        ctrl.toggle_overlay("trends")
    elif key in ("1", "2", "3", "4"):
        _dispatch({"op": "FIRE_WHISKER", "slot": int(key)})
    elif key == ".":
        ctrl.step_forward(loop=False)
    elif key == ",":
        ctrl.step_back()
    elif key in ("+", "="):
        ctrl.set_speed(delta=1)
        ctrl.status_banner = f"Speed {ctrl.speed:g}x"
    elif key == "-":
        ctrl.set_speed(delta=-1)
        ctrl.status_banner = f"Speed {ctrl.speed:g}x"
    elif key == "0":
        ctrl.restart()
        ctrl.status_banner = "Restarted trace"

    return True


def render_once(
    ctrl: KVTopController,
    width: Optional[int] = None,
    height: Optional[int] = None,
    force_terminal: bool = True,
) -> str:
    """Render a single frame to a string (used by `--once` and unit tests)."""
    console = Console(
        width=width or 120,
        height=height or 36,
        color_system="truecolor",
        force_terminal=force_terminal,
        record=True,
    )
    renderable = render_frame(ctrl, width=console.width, height=console.height)
    console.print(renderable)
    return console.export_text(styles=False)


def run_tui(
    ctrl: KVTopController,
    loop_playback: bool = True,
    remote_client: Optional[KVStreamClient] = None,
    base_step_sec: float = 0.45,
) -> None:
    """Run interactive full-screen Rich Live TUI over SSH/tmux with zero flicker."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        # Fallback cleanly if invoked in a non-interactive pipe
        console = Console(color_system="truecolor")
        console.print(render_frame(ctrl, width=console.size.width, height=console.size.height))
        return

    console = Console(color_system="truecolor")
    fd = sys.stdin.fileno()
    posix_tty = termios is not None and tty is not None and os.name != "nt"
    old_settings = termios.tcgetattr(fd) if posix_tty else None
    last_step_time = time.monotonic()

    try:
        if posix_tty:
            tty.setcbreak(fd)
        with Live(
            render_frame(ctrl, width=console.size.width, height=console.size.height),
            console=console,
            screen=True,
            auto_refresh=False,
        ) as live:
            live.refresh()
            while True:
                key = _read_key_nonblocking(timeout=0.05)
                dirty = False
                if key is not None:
                    if not handle_key(ctrl, key, remote_client=remote_client):
                        break
                    dirty = True

                now = time.monotonic()
                interval = base_step_sec / max(0.1, ctrl.speed)
                if ctrl.attach_session is not None:
                    if (now - last_step_time) >= min(0.25, interval):
                        last_step_time = now
                        if ctrl.poll_attach():
                            dirty = True
                elif not ctrl.frozen and remote_client is None and (now - last_step_time) >= interval:
                    moved = ctrl.step_forward(loop=loop_playback)
                    last_step_time = now
                    if moved:
                        dirty = True

                if dirty:
                    live.update(
                        render_frame(ctrl, width=console.size.width, height=console.size.height),
                        refresh=True,
                    )
    finally:
        if posix_tty and old_settings is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
