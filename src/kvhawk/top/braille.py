"""High-resolution Unicode Braille (2x4 sub-pixel) and half-block (▀▄) 24-bit TrueColor renderers."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from rich.style import Style
from rich.text import Text

# Unicode Braille dot bitmask for (dx in {0, 1}, dy in {0, 1, 2, 3})
_BRAILLE_BITS: Tuple[Tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


class BrailleCanvas:
    """2x4 sub-pixel Unicode Braille canvas with 24-bit TrueColor per cell."""

    def __init__(self, width_chars: int, height_chars: int) -> None:
        self.width_chars = max(4, width_chars)
        self.height_chars = max(2, height_chars)
        self.px_w = self.width_chars * 2
        self.px_h = self.height_chars * 4
        self._bits: List[List[int]] = [[0] * self.width_chars for _ in range(self.height_chars)]
        self._colors: List[List[Optional[str]]] = [[None] * self.width_chars for _ in range(self.height_chars)]
        self._labels: Dict[Tuple[int, int], Tuple[str, str]] = {}

    def set_pixel(self, x: int, y: int, color: str = "#38bdf8") -> None:
        if x < 0 or y < 0 or x >= self.px_w or y >= self.px_h:
            return
        cx = x // 2
        cy = y // 4
        dx = x % 2
        dy = y % 4
        self._bits[cy][cx] |= _BRAILLE_BITS[dy][dx]
        self._colors[cy][cx] = color

    def draw_line(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        color: str = "#38bdf8",
        phase: int = 0,
        dashed: bool = False,
    ) -> None:
        """Bresenham line with optional animated dash phase for attention beams."""
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        step = 0
        x, y = x0, y0
        while True:
            if not dashed or ((step + phase) % 4 != 0):
                self.set_pixel(x, y, color)
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x += sx
            if e2 <= dx:
                err += dx
                y += sy
            step += 1

    def draw_circle(self, cx: int, cy: int, radius: float, color: str, filled: bool = False) -> None:
        r_int = max(1, int(math.ceil(radius)))
        r_sq = radius * radius
        inner_sq = max(0.0, (radius - 1.2) ** 2)
        for dy in range(-r_int, r_int + 1):
            for dx in range(-r_int, r_int + 1):
                d2 = dx * dx + dy * dy
                if filled:
                    if d2 <= r_sq:
                        self.set_pixel(cx + dx, cy + dy, color)
                else:
                    if inner_sq <= d2 <= r_sq:
                        self.set_pixel(cx + dx, cy + dy, color)

    def put_label(self, char_x: int, char_y: int, text: str, color: str = "#e2e8f0") -> None:
        if 0 <= char_y < self.height_chars:
            for i, ch in enumerate(text):
                tx = char_x + i
                if 0 <= tx < self.width_chars:
                    self._labels[(tx, char_y)] = (ch, color)

    def render(self) -> Text:
        out = Text()
        for cy in range(self.height_chars):
            for cx in range(self.width_chars):
                if (cx, cy) in self._labels:
                    ch, col = self._labels[(cx, cy)]
                    out.append(ch, style=Style(color=col, bold=True))
                else:
                    bits = self._bits[cy][cx]
                    ch = chr(0x2800 + bits) if bits else " "
                    col = self._colors[cy][cx]
                    if col and bits:
                        out.append(ch, style=col)
                    else:
                        out.append(ch)
            if cy < self.height_chars - 1:
                out.append("\n")
        return out


def _sonar_rgb(val: float) -> str:
    """Submarine HeadMem Sonar 24-bit color ramp: deep navy -> cyan -> emerald -> amber -> magenta."""
    v = max(0.0, min(1.0, val))
    if v < 0.25:
        t = v / 0.25
        r, g, b = int(10 + 10 * t), int(22 + 58 * t), int(48 + 92 * t)
    elif v < 0.50:
        t = (v - 0.25) / 0.25
        r, g, b = int(20 + 18 * t), int(80 + 130 * t), int(140 + 70 * t)
    elif v < 0.78:
        t = (v - 0.50) / 0.28
        r, g, b = int(38 + 207 * t), int(210 - 20 * t), int(210 - 170 * t)
    else:
        t = (v - 0.78) / 0.22
        r, g, b = int(245 + 10 * t), int(190 - 115 * t), int(40 + 150 * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def render_sonar_waterfall(history: List[List[float]], width: int, height: int) -> Text:
    """Render a scrolling 24-bit TrueColor half-block (▀) spectrogram across global layers."""
    width = max(8, width)
    height = max(2, height)
    num_rows_px = height * 2

    # Pad or slice history to fill vertical pixel rows (newest at top)
    rows: List[List[float]] = []
    recent = list(reversed(history[-num_rows_px:]))
    for r in recent:
        rows.append(r if r else [0.05] * 16)
    while len(rows) < num_rows_px:
        rows.append([0.04] * 16)

    def _sample(row: List[float], x: int) -> float:
        if not row:
            return 0.04
        idx = min(len(row) - 1, int(x * len(row) / width))
        return row[idx]

    out = Text()
    for cy in range(height):
        top_row = rows[cy * 2]
        bot_row = rows[cy * 2 + 1]
        for cx in range(width):
            c_top = _sonar_rgb(_sample(top_row, cx))
            c_bot = _sonar_rgb(_sample(bot_row, cx))
            out.append("▀", style=Style(color=c_top, bgcolor=c_bot))
        if cy < height - 1:
            out.append("\n")
    return out


def render_g1_ecg(history: List[float], width: int, height: int) -> Text:
    """Render live Braille sparkline of G1 active heads (13.2% REFLEX -> 78% PROCEDURAL)."""
    canvas = BrailleCanvas(max(10, width), max(2, height))
    # Horizontal reference baseline for REFLEX 13.2%
    y_reflex = canvas.px_h - 1 - int((13.2 / 100.0) * (canvas.px_h - 1))
    for x in range(0, canvas.px_w, 3):
        canvas.set_pixel(x, y_reflex, "#334155")

    vals = history[-canvas.px_w :] if history else [13.2]
    if len(vals) == 1:
        vals = [vals[0], vals[0]]

    n = len(vals)
    prev_pt: Optional[Tuple[int, int]] = None
    for i, val in enumerate(vals):
        px = int(i * (canvas.px_w - 1) / max(1, n - 1))
        clamped = max(0.0, min(100.0, val))
        py = canvas.px_h - 1 - int((clamped / 100.0) * (canvas.px_h - 1))
        if clamped >= 60.0:
            col = "#f472b6"  # PROCEDURAL magenta
        elif clamped >= 25.0:
            col = "#fbbf24"  # CARTRIDGE amber
        else:
            col = "#34d399"  # REFLEX emerald
        if prev_pt is not None:
            canvas.draw_line(prev_pt[0], prev_pt[1], px, py, color=col)
        else:
            canvas.set_pixel(px, py, col)
        prev_pt = (px, py)

    return canvas.render()
