"""Generate a framed clync-share Slack bot avatar from an owner's profile image.

Applies a smooth prism gradient bezel with an integrated bottom-right lobe carrying
the clync-share `CS` monogram. Outputs an unrounded square PNG (default 1024x1024,
per Slack app icon guidelines; Slack rounds corners at render time). Uses Python
stdlib plus `rsvg-convert` (no Pillow dependency).
"""
from __future__ import annotations

import argparse
import base64
import mimetypes
import subprocess
import tempfile
from pathlib import Path

DEFAULT_SIZE = 1024
VIEWBOX = 512
FRAME_W = 30
GUTTER_W = 9
INNER_PAD = FRAME_W + GUTTER_W
OUTER_R = 92
BEZEL_IN_R = OUTER_R - FRAME_W

# Vector paths for the clync-share CS monogram (raw bbox x:[294..939], y:[345..900]).
CS_PATH_1 = (
    "M 921,345 H 568 C 417,345 294,468 294,622 C 294,727 351,819 440,870 "
    "L 504,799 C 435,762 388,697 388,622 C 388,518 468,433 568,433 H 847 Z"
)
CS_PATH_2 = (
    "M 820,506 H 575 C 519,506 476,552 476,615 C 476,676 519,726 575,726 "
    "H 789 C 813,726 831,745 831,769 C 831,792 813,811 789,811 H 544 "
    "L 466,900 H 797 C 875,900 939,842 939,771 C 939,699 878,642 797,642 "
    "H 609 C 581,642 565,619 570,586 H 896 Z"
)
CS_RAW_CX = 616.5
CS_RAW_CY = 622.5
CS_RAW_W = 645.0


def _notched_window_path(pad: float, rc: float, ext_w: float, ext_h: float, rf: float, ri: float) -> str:
    left, top, right, bottom = pad, pad, VIEWBOX - pad, VIEWBOX - pad
    xc, yc = right - ext_w, bottom - ext_h
    return (
        f"M {left + rc:.2f},{top:.2f} "
        f"L {right - rc:.2f},{top:.2f} "
        f"A {rc:.2f},{rc:.2f} 0 0 1 {right:.2f},{top + rc:.2f} "
        f"L {right:.2f},{yc - rf:.2f} "
        f"A {rf:.2f},{rf:.2f} 0 0 1 {right - rf:.2f},{yc:.2f} "
        f"L {xc + ri:.2f},{yc:.2f} "
        f"A {ri:.2f},{ri:.2f} 0 0 0 {xc:.2f},{yc + ri:.2f} "
        f"L {xc:.2f},{bottom - rf:.2f} "
        f"A {rf:.2f},{rf:.2f} 0 0 1 {xc - rf:.2f},{bottom:.2f} "
        f"L {left + rc:.2f},{bottom:.2f} "
        f"A {rc:.2f},{rc:.2f} 0 0 1 {left:.2f},{bottom - rc:.2f} "
        f"L {left:.2f},{top + rc:.2f} "
        f"A {rc:.2f},{rc:.2f} 0 0 1 {left + rc:.2f},{top:.2f} Z"
    )


def _image_data_uri(src_path: Path) -> str:
    raw = src_path.read_bytes()
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        mime = mimetypes.guess_type(src_path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def build_composite_svg(src_path: Path, size: int = DEFAULT_SIZE) -> str:
    """Return a self-contained SVG compositing `src_path` inside the prism CS bezel."""
    win = _notched_window_path(FRAME_W, BEZEL_IN_R, ext_w=160, ext_h=146, rf=28, ri=44)
    scale = 116.0 / CS_RAW_W
    inner = VIEWBOX - 2 * INNER_PAD
    href = _image_data_uri(src_path)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {VIEWBOX} {VIEWBOX}">
  <defs>
    <linearGradient id="prism" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#22D3EE"/>
      <stop offset="36%" stop-color="#818CF8"/>
      <stop offset="70%" stop-color="#E879F9"/>
      <stop offset="100%" stop-color="#F59E0B"/>
    </linearGradient>
    <clipPath id="viewport">
      <path d="{win}"/>
    </clipPath>
  </defs>
  <rect width="{VIEWBOX}" height="{VIEWBOX}" fill="#0B0F1A"/>
  <image href="{href}" x="{INNER_PAD}" y="{INNER_PAD}" width="{inner}" height="{inner}" preserveAspectRatio="xMidYMid slice" clip-path="url(#viewport)"/>
  <path d="{win}" fill="none" stroke="#0B0F1A" stroke-width="{GUTTER_W * 2}" stroke-linejoin="round"/>
  <path fill-rule="evenodd" fill="url(#prism)" d="M 0,0 H {VIEWBOX} V {VIEWBOX} H 0 Z {win}"/>
  <g transform="translate(412.00,420.00) scale({scale:.5f}) translate(-{CS_RAW_CX},-{CS_RAW_CY})" fill="#0B0F1A">
    <path d="{CS_PATH_1}"/>
    <path d="{CS_PATH_2}"/>
  </g>
</svg>"""


def render_bot_avatar(src_path: Path, out_path: Path, *, size: int = DEFAULT_SIZE) -> Path:
    """Composite the owner's avatar inside the clync-share prism CS frame and write a square PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    svg = build_composite_svg(src_path, size=size)
    with tempfile.TemporaryDirectory() as tmp:
        svg_path = Path(tmp) / "avatar.svg"
        svg_path.write_text(svg, encoding="utf-8")
        subprocess.run(
            ["rsvg-convert", "-w", str(size), "-h", str(size), str(svg_path), "-o", str(out_path)],
            check=True,
        )
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render a framed clync-share Slack bot avatar PNG")
    ap.add_argument("input", type=Path, help="source avatar image (PNG/JPG)")
    ap.add_argument("output", type=Path, help="output framed PNG path")
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE, help=f"output square size in px (default: {DEFAULT_SIZE})")
    args = ap.parse_args(argv)
    render_bot_avatar(args.input, args.output, size=args.size)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
