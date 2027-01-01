#!/usr/bin/env python3
"""
build.py — Convert photo.jpg into a self-contained GitHub profile card
(profile.svg + README.md + preview.png).

Pipeline:
  1. Remove background with rembg (u2net_human_seg), with cached ONNX fallback
     via OpenCV DNN if rembg isn't installed in this environment.
  2. Crop to head, neck, and upper shoulders (head ~70% of crop height).
  3. Grayscale + light bilateral filter (d=5, sigmaColor=20, sigmaSpace=5).
  4. Blend 70% bilateral + 30% CLAHE (clipLimit=1.5, tileGridSize=(4, 4)).
  5. Unsharp mask: 1.9 * image - 0.9 * GaussianBlur(sigma=4).
  6. Resize to 112 columns (character height = 1.75 * character width).
  7. Stretch 2nd-98th percentile of subject pixels to [0, 1], then lift shadows:
     v = 0.12 + 0.88 * v
  8. Character ramp "::-=+*#%@@" (alpha < 0.5 -> space).
  9. Color each foreground character across 32 steps from #343c48 to #ffffff
     with a 0.35px stroke of the same color.
"""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

import cv2
import numpy as np
from PIL import Image


# ============================================================
# CONSTANTS
# ============================================================

RAMP = "::-=+*#%@@"
COLOR_STEPS = 32
COLOR_DARK = (0x34, 0x3C, 0x48)   # #343c48
COLOR_LIGHT = (0xFF, 0xFF, 0xFF)  # #ffffff

CARD_WIDTH = 850
PORTRAIT_X = 20
PORTRAIT_WIDTH = 410
DIVIDER_X = 438
INFO_X = 446
RIGHT_PAD = 20
RIGHT_EDGE = CARD_WIDTH - RIGHT_PAD

COLORS = {
    "bg": "#0d1117",
    "header": "#161b22",
    "border": "#30363d",
    "divider": "#21262d",
    "blue": "#58a6ff",
    "green": "#3fb950",
    "text": "#c9d1d9",
    "muted": "#8b949e",
    "dot_red": "#ff5f56",
    "dot_yellow": "#ffbd2e",
    "dot_green": "#27c93f",
}

FONT_STACK = "Consolas, 'DejaVu Sans Mono', Menlo, monospace"

TITLE = "sumit90asa-coder — zsh"
PROMPT_TEXT = "neofetch --profile"
FOOTER_LEFT = "open to internships / collaborations"
FOOTER_RIGHT = "last updated 1 Jan 2027"

CONTENT = [
    ("HEADER", "sumit soni"),
    ("Role", "Full Stack Developer"),
    ("Edu", "B.Sc. Information Technology · Mumbai"),
    ("Focus", "Backend Engineering · Full Stack · AI"),

    ("SECTION", "~/stack"),
    ("Lang", "Python · JavaScript · SQL"),
    ("Backend", "Django · DRF · Flask · REST APIs"),
    ("Frontend", "React · Vite · Tailwind CSS"),
    ("Data", "PostgreSQL · MySQL · Redis"),
    ("Tools", "Docker · Git · GitHub · Vercel"),

    ("SECTION", "~/projects"),
    ("SecureMail", "Privacy-first web + mobile mail platform"),
    ("CareConnect", "Healthcare and wellness technology platform"),
    ("CryptoEvo", "Interactive cryptography learning platform"),

    ("SECTION", "~/highlights"),
    ("Build", "Full-stack web and mobile product experiences"),
    ("Explore", "AI integrations · scalable APIs · open source"),

    ("SECTION", "~/reach"),
    ("GitHub", "github.com/sumit90asa-coder"),
    ("LinkedIn", "linkedin.com/in/sumit-soni-dev"),
]


# ============================================================
# COLOR PALETTE (32 steps #343c48 -> #ffffff)
# ============================================================

def make_palette(steps: int = COLOR_STEPS) -> list[str]:
    palette = []
    for i in range(steps):
        t = i / max(1, steps - 1)
        r = round(COLOR_DARK[0] + t * (COLOR_LIGHT[0] - COLOR_DARK[0]))
        g = round(COLOR_DARK[1] + t * (COLOR_LIGHT[1] - COLOR_DARK[1]))
        b = round(COLOR_DARK[2] + t * (COLOR_LIGHT[2] - COLOR_DARK[2]))
        palette.append(f"#{r:02x}{g:02x}{b:02x}")
    return palette


PALETTE = make_palette(COLOR_STEPS)


# ============================================================
# STEP 1: BACKGROUND REMOVAL
# ============================================================

def _u2net_cv2_remove(img: Image.Image, model_path: Path) -> Image.Image:
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    orig_h, orig_w = rgb.shape[:2]

    inp = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_LINEAR)
    inp = inp / max(float(inp.max()), 1.0)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = (inp - mean) / std
    blob = np.transpose(inp, (2, 0, 1))[np.newaxis, ...]

    net = cv2.dnn.readNetFromONNX(str(model_path))
    net.setInput(blob)
    pred = net.forward()
    if isinstance(pred, (list, tuple)):
        pred = pred[0]
    mask = pred[0, 0]
    mn, mx = float(mask.min()), float(mask.max())
    mask = (mask - mn) / max(mx - mn, 1e-6)
    mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    alpha = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb.astype(np.uint8), alpha]), mode="RGBA")


def remove_background(src_path: Path, cutout_path: Path, force: bool = False) -> Image.Image:
    if cutout_path.exists() and not force:
        print(f"[1/9] Using cached cutout: {cutout_path}")
        return Image.open(cutout_path).convert("RGBA")

    img = Image.open(src_path).convert("RGBA")
    try:
        from rembg import new_session, remove

        print(f"[1/9] Removing background with rembg (u2net_human_seg): {src_path}")
        session = new_session("u2net_human_seg")
        cut = remove(img, session=session)
    except ImportError:
        u2net_dir = Path.home() / ".u2net"
        human_model = u2net_dir / "u2net_human_seg.onnx"
        default_model = u2net_dir / "u2net.onnx"
        model_path = human_model if human_model.exists() else default_model
        if not model_path.exists():
            raise RuntimeError(
                "rembg is not installed and no cached ONNX model was found in ~/.u2net/."
            )
        print(
            f"[1/9] rembg package not installed; using cached model via OpenCV DNN: {model_path.name}"
        )
        cut = _u2net_cv2_remove(img, model_path)

    cutout_path.parent.mkdir(parents=True, exist_ok=True)
    cut.save(cutout_path)
    print(f"      Saved cutout: {cutout_path}")
    return cut


# ============================================================
# STEP 2: CROP HEAD, NECK, UPPER SHOULDERS (~70% HEAD HEIGHT)
# ============================================================

def crop_portrait(
    cutout: Image.Image,
    crop_box: tuple[float, float, float, float],
    crop_path: Path,
) -> Image.Image:
    w, h = cutout.size
    x0 = max(0, round(crop_box[0] * w))
    y0 = max(0, round(crop_box[1] * h))
    x1 = min(w, round(crop_box[2] * w))
    y1 = min(h, round(crop_box[3] * h))
    cropped = cutout.crop((x0, y0, x1, y1))
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(crop_path)
    print(
        f"[2/9] Cropped box ({x0},{y0})-({x1},{y1}) -> {cropped.size[0]}x{cropped.size[1]}px "
        f"(saved {crop_path})"
    )
    return cropped


# ============================================================
# STEPS 3-9: IMAGE -> COLORED ASCII ROWS
# ============================================================

def image_to_ascii_grid(
    cropped: Image.Image,
    cols: int = 112,
    char_aspect: float = 1.75,
) -> list[list[tuple[str, str | None]]]:
    rgba = np.asarray(cropped, dtype=np.uint8)
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3]
    crop_h, crop_w = alpha.shape

    # Step 3: Grayscale + light bilateral filter (5, 20, 5)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bilateral = cv2.bilateralFilter(gray, d=5, sigmaColor=20, sigmaSpace=5).astype(np.float32)

    # Step 4: Blend 70% bilateral + 30% CLAHE (clipLimit 1.5, grid 4x4)
    # Fill transparent background with median subject brightness before CLAHE to avoid halo
    fg = alpha >= 0.5
    if not fg.any():
        raise RuntimeError("Crop contains no foreground pixels (alpha >= 0.5).")
    clahe_input = gray.copy()
    clahe_input[~fg] = np.uint8(np.median(gray[fg]))
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
    clahe_img = clahe.apply(clahe_input).astype(np.float32)
    blended = 0.70 * bilateral + 0.30 * clahe_img

    # Step 5: Unsharp mask: 1.9 * image - 0.9 * gaussian(sigma=4)
    blurred = cv2.GaussianBlur(blended, (0, 0), sigmaX=4.0)
    sharpened = np.clip(1.9 * blended - 0.9 * blurred, 0.0, 255.0)

    # Step 6: Resize to 112 columns; char height = 1.75 * char width
    rows = max(1, round(cols * (crop_h / crop_w) / char_aspect))
    small_img = cv2.resize(sharpened, (cols, rows), interpolation=cv2.INTER_AREA)
    small_alpha = cv2.resize(alpha, (cols, rows), interpolation=cv2.INTER_AREA)

    # Step 7: Stretch 2nd-98th percentile of subject pixels to [0, 1], lift shadows: v = 0.12 + 0.88 * v
    small_fg = small_alpha >= 0.5
    vals = small_img[small_fg]
    p2 = float(np.percentile(vals, 2))
    p98 = float(np.percentile(vals, 98))
    norm = np.clip((small_img - p2) / max(1e-6, p98 - p2), 0.0, 1.0)
    lifted = 0.12 + 0.88 * norm

    # Steps 8 & 9: Map to ramp "::-=+*#%@@" and 32-step color palette (#343c48 -> #ffffff)
    ramp_max = len(RAMP) - 1
    color_max = len(PALETTE) - 1
    grid: list[list[tuple[str, str | None]]] = []

    for y in range(rows):
        row: list[tuple[str, str | None]] = []
        for x in range(cols):
            if small_alpha[y, x] < 0.5:
                row.append((" ", None))
                continue
            v = float(lifted[y, x])
            r_idx = max(0, min(ramp_max, round(v * ramp_max)))
            c_idx = max(0, min(color_max, round(v * color_max)))
            row.append((RAMP[r_idx], PALETTE[c_idx]))
        grid.append(row)

    # Trim blank top/bottom rows
    while grid and all(c is None for _, c in grid[0]):
        grid.pop(0)
    while grid and all(c is None for _, c in grid[-1]):
        grid.pop()

    print(f"[3-9] Generated ASCII grid: {cols} cols x {len(grid)} rows (char aspect {char_aspect})")
    return grid


# ============================================================
# SVG BUILDER
# ============================================================

def _escape(text: str) -> str:
    return xml_escape(text, {'"': "&quot;", "'": "&apos;"})


def _row_to_tspans(row: list[tuple[str, str | None]]) -> str:
    """Group consecutive characters with the same color into <tspan> elements."""
    spans: list[str] = []
    cur_color = None
    cur_chars: list[str] = []

    def flush():
        if not cur_chars:
            return
        text = _escape("".join(cur_chars))
        if cur_color is None:
            spans.append(text)
        else:
            spans.append(
                f'<tspan fill="{cur_color}" stroke="{cur_color}" stroke-width="0.35">{text}</tspan>'
            )

    for ch, col in row:
        if col != cur_color and cur_chars:
            flush()
            cur_chars = []
        cur_color = col
        cur_chars.append(ch)
    flush()
    return "".join(spans)


def build_svg(grid: list[list[tuple[str, str | None]]], char_aspect: float = 1.75) -> str:
    cols = len(grid[0])
    num_rows = len(grid)

    header_h = 38
    prompt_h = 28
    footer_h = 40
    top_content_y = header_h + prompt_h + 6

    cell_w = PORTRAIT_WIDTH / cols
    line_h = cell_w * char_aspect
    portrait_h = num_rows * line_h
    ascii_font_size = cell_w / 0.58

    # Info panel typography sized carefully so longest line fits inside 850px card width
    # Available right width from VALUE_X to RIGHT_EDGE:
    # INFO_X = 446, LABEL_WIDTH = 80 -> VALUE_X = 526, RIGHT_EDGE = 830 -> 304px for 45 chars
    # At 10.6px monospace (~6.36px/char), 45 chars = ~286px (fits comfortably with margin!)
    value_x = INFO_X + 82
    info_font_size = 10.6
    name_font_size = 15.5
    row_step = 16.8
    section_gap = 10.0
    section_step = 18.0

    total_info_h = 0.0
    for label, _ in CONTENT:
        if label == "HEADER":
            total_info_h += 32.0
        elif label == "SECTION":
            total_info_h += section_gap + section_step
        else:
            total_info_h += row_step

    body_h = max(portrait_h, total_info_h) + 20.0
    card_height = round(top_content_y + body_h + footer_h)

    portrait_y0 = top_content_y + (body_h - 10.0 - portrait_h) / 2.0
    info_y = top_content_y + (body_h - 10.0 - total_info_h) / 2.0 + 14.0

    parts: list[str] = [
        f'<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{CARD_WIDTH}" height="{card_height}" '
        f'viewBox="0 0 {CARD_WIDTH} {card_height}" role="img" aria-label="Sumit Soni — Full Stack Developer">',
        "<style>",
        f"  .mono {{ font-family: {FONT_STACK}; }}",
        f"  .ascii {{ font-size: {ascii_font_size:.2f}px; }}",
        f'  .title {{ fill: {COLORS["muted"]}; font-size: 11.5px; }}',
        f'  .prompt {{ fill: {COLORS["text"]}; font-size: 11.5px; }}',
        f'  .name {{ fill: {COLORS["blue"]}; font-size: {name_font_size:.1f}px; font-weight: 700; }}',
        f'  .section {{ fill: {COLORS["blue"]}; font-size: {info_font_size + 0.6:.1f}px; font-weight: 700; }}',
        f'  .label {{ fill: {COLORS["green"]}; font-size: {info_font_size:.1f}px; font-weight: 700; }}',
        f'  .value {{ fill: {COLORS["text"]}; font-size: {info_font_size:.1f}px; }}',
        f'  .footer {{ fill: {COLORS["text"]}; font-size: 11px; }}',
        f'  .footer-muted {{ fill: {COLORS["muted"]}; font-size: 10.5px; }}',
        f'  .cursor {{ fill: {COLORS["green"]}; }}',
        "</style>",
        "",
        f'<rect x="0.5" y="0.5" width="{CARD_WIDTH - 1}" height="{card_height - 1}" rx="12" '
        f'fill="{COLORS["bg"]}" stroke="{COLORS["border"]}" stroke-width="1"/>',
        "",
        f'<path d="M 12.5 0.5 H {CARD_WIDTH - 12.5} A 12 12 0 0 1 {CARD_WIDTH - 0.5} 12.5 '
        f'V {header_h} H 0.5 V 12.5 A 12 12 0 0 1 12.5 0.5 Z" fill="{COLORS["header"]}"/>',
        f'<line x1="0.5" y1="{header_h}" x2="{CARD_WIDTH - 0.5}" y2="{header_h}" stroke="{COLORS["border"]}" stroke-width="1"/>',
        "",
        f'<circle cx="20" cy="{header_h / 2:.0f}" r="5.5" fill="{COLORS["dot_red"]}"/>',
        f'<circle cx="38" cy="{header_h / 2:.0f}" r="5.5" fill="{COLORS["dot_yellow"]}"/>',
        f'<circle cx="56" cy="{header_h / 2:.0f}" r="5.5" fill="{COLORS["dot_green"]}"/>',
        f'<text x="{CARD_WIDTH / 2:.0f}" y="{header_h / 2 + 4:.1f}" text-anchor="middle" class="mono title">{_escape(TITLE)}</text>',
        "",
        f'<text x="{PORTRAIT_X}" y="{header_h + 21}" class="mono prompt" xml:space="preserve">'
        f'<tspan fill="{COLORS["green"]}" font-weight="700">➜</tspan> '
        f'<tspan fill="{COLORS["blue"]}">~</tspan> {_escape(PROMPT_TEXT)}</text>',
        "",
        f'<line x1="{DIVIDER_X}" y1="{top_content_y}" x2="{DIVIDER_X}" '
        f'y2="{top_content_y + body_h - 10:.1f}" stroke="{COLORS["divider"]}" stroke-width="1"/>',
        "",
        f'<g aria-label="ASCII portrait of Sumit Soni">',
    ]

    for i, row in enumerate(grid):
        y = portrait_y0 + (i + 0.80) * line_h
        tspans = _row_to_tspans(row)
        parts.append(
            f'  <text x="{PORTRAIT_X}" y="{y:.2f}" class="mono ascii" '
            f'xml:space="preserve" textLength="{PORTRAIT_WIDTH}" '
            f'lengthAdjust="spacingAndGlyphs">{tspans}</text>'
        )

    parts.append("</g>")
    parts.append("")

    for label, value in CONTENT:
        if label == "HEADER":
            parts.append(
                f'<text x="{INFO_X}" y="{info_y:.1f}" class="mono name" xml:space="preserve">{_escape(value)}</text>'
            )
            info_y += 9.0
            parts.append(
                f'<line x1="{INFO_X}" y1="{info_y:.1f}" x2="{RIGHT_EDGE}" y2="{info_y:.1f}" '
                f'stroke="{COLORS["border"]}" stroke-width="1"/>'
            )
            info_y += 20.0
        elif label == "SECTION":
            info_y += section_gap
            parts.append(
                f'<text x="{INFO_X}" y="{info_y:.1f}" class="mono section" xml:space="preserve">{_escape(value)}</text>'
            )
            info_y += section_step
        else:
            parts.append(
                f'<text x="{INFO_X}" y="{info_y:.1f}" class="mono label" xml:space="preserve">{_escape(label)}</text>'
            )
            parts.append(
                f'<text x="{value_x}" y="{info_y:.1f}" class="mono value" xml:space="preserve">{_escape(value)}</text>'
            )
            info_y += row_step

    footer_line_y = card_height - footer_h
    footer_text_y = card_height - 15
    parts.extend([
        "",
        f'<line x1="0.5" y1="{footer_line_y}" x2="{CARD_WIDTH - 0.5}" y2="{footer_line_y}" '
        f'stroke="{COLORS["divider"]}" stroke-width="1"/>',
        f'<text x="{PORTRAIT_X}" y="{footer_text_y}" class="mono footer" xml:space="preserve">'
        f'<tspan fill="{COLORS["green"]}" font-weight="700">➜</tspan> '
        f'<tspan fill="{COLORS["blue"]}">~</tspan> {_escape(FOOTER_LEFT)}</text>',
        f'<text x="{RIGHT_EDGE}" y="{footer_text_y}" text-anchor="end" class="mono footer-muted" '
        f'xml:space="preserve">{_escape(FOOTER_RIGHT)}</text>',
        "</svg>",
    ])

    return "\n".join(parts) + "\n"


# ============================================================
# VALIDATION & RENDERING
# ============================================================

def validate_xml(svg_path: Path) -> None:
    text = svg_path.read_text(encoding="utf-8")
    ET.fromstring(text)
    print(f"XML validation passed: {svg_path}")


def render_png(svg_path: Path, png_path: Path, width: int = 850, scale: int = 2) -> None:
    import shutil
    import subprocess

    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        subprocess.run(
            [rsvg, "-w", str(width * scale), "-o", str(png_path), str(svg_path)],
            check=True,
        )
        print(f"Rendered PNG with rsvg-convert ({width}px @{scale}x): {png_path}")
        return

    from playwright.sync_api import sync_playwright

    svg_text = svg_path.read_text(encoding="utf-8")
    html = f"""<!doctype html>
<html>
<head><meta charset="utf-8">
<style>
  html, body {{ margin: 0; padding: 0; background: #0d1117; display: inline-block; }}
  svg {{ width: {width}px; height: auto; display: block; }}
</style></head>
<body>{svg_text}</body></html>"""

    png_path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width + 20, "height": 900}, device_scale_factor=scale)
        page.set_content(html, wait_until="load")
        page.locator("svg").screenshot(path=str(png_path))
        browser.close()
    print(f"Rendered PNG with Playwright ({width}px @{scale}x; rsvg-convert not installed): {png_path}")


def write_readme(readme_path: Path) -> None:
    readme_path.write_text(
        '<div align="center">\n\n'
        '<img alt="Sumit Soni — Full Stack Developer" src="./profile.svg" width="100%">\n\n'
        '</div>\n',
        encoding="utf-8",
    )
    print(f"Wrote {readme_path}")


# ============================================================
# CLI
# ============================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Convert photo.jpg into profile.svg + README.md")
    ap.add_argument("--src", type=Path, default=Path("photo.jpg"))
    ap.add_argument("--cutout", type=Path, default=Path("cutout.png"))
    ap.add_argument("--crop-out", type=Path, default=Path("crop.png"))
    ap.add_argument("--crop", type=str, default="0.293,0.061,0.728,0.511", help="x0,y0,x1,y1 (0..1)")
    ap.add_argument("--cols", type=int, default=112)
    ap.add_argument("--aspect", type=float, default=1.75)
    ap.add_argument("--out-svg", type=Path, default=Path("profile.svg"))
    ap.add_argument("--out-png", type=Path, default=Path("preview.png"))
    ap.add_argument("--out-readme", type=Path, default=Path("README.md"))
    ap.add_argument("--stage", choices=["cutout", "all"], default="all")
    ap.add_argument("--force-cutout", action="store_true")
    args = ap.parse_args()

    crop_box = tuple(float(v) for v in args.crop.split(","))
    assert len(crop_box) == 4, "--crop must be x0,y0,x1,y1"

    cutout = remove_background(args.src, args.cutout, force=args.force_cutout)
    cropped = crop_portrait(cutout, crop_box, args.crop_out)

    if args.stage == "cutout":
        print("Stopped after cutout & crop stage for review.")
        return

    grid = image_to_ascii_grid(cropped, cols=args.cols, char_aspect=args.aspect)
    svg = build_svg(grid, char_aspect=args.aspect)
    args.out_svg.write_text(svg, encoding="utf-8")
    print(f"Wrote {args.out_svg} ({len(svg)} bytes)")

    validate_xml(args.out_svg)
    render_png(args.out_svg, args.out_png, width=850, scale=2)
    write_readme(args.out_readme)


if __name__ == "__main__":
    main()
