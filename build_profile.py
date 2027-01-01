#!/usr/bin/env python3
"""
Generate a self-contained terminal-style GitHub profile SVG (profile.svg)
with a high-contrast ASCII portrait converted from photo.png using rembg + CLAHE.
"""

import argparse
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

RAMP = " .:-=+*#%@"

USERNAME = "sumit90asa-coder"
TITLE = f"{USERNAME} — zsh"

# Exact profile content
PROFILE_SECTIONS = [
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

FOOTER_LEFT = "open to internships / collaborations"
FOOTER_RIGHT = "last updated 1 Jan 2027"

# Clean terminal palette (single off-white for ASCII portrait, no purple, no gradients)
COLORS = {
    "bg": "#0d1117",
    "header": "#161b22",
    "border": "#30363d",
    "divider": "#21262d",
    "ascii": "#e6edf3",     # Single off-white color for portrait
    "text": "#e6edf3",
    "muted": "#8b949e",
    "green": "#3fb950",
    "blue": "#58a6ff",
    "amber": "#d29922",
    "dot_red": "#ff5f56",
    "dot_yellow": "#ffbd2e",
    "dot_green": "#27c93f",
}

FONT_STACK = (
    "'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, "
    "'DejaVu Sans Mono', 'Courier New', monospace"
)


# ============================================================
# BACKGROUND REMOVAL (rembg, cached)
# ============================================================

def _remove_bg_u2net_cv2(img: Image.Image, model_path: Path) -> Image.Image:
    """Run the cached rembg u2net.onnx model directly via OpenCV DNN."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    orig_h, orig_w = rgb.shape[:2]

    # Exact rembg u2net preprocessing: resize to 320x320, /max, ImageNet mean/std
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

    # Min-max normalize and resize back to original dimensions
    mn, mx = float(mask.min()), float(mask.max())
    mask = (mask - mn) / max(mx - mn, 1e-6)
    mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    alpha = np.clip(mask * 255.0, 0, 255).astype(np.uint8)

    rgba = np.dstack([rgb.astype(np.uint8), alpha])
    return Image.fromarray(rgba, mode="RGBA")


def get_cutout(src_path: Path, cache_path: Path | None = None) -> Image.Image:
    if cache_path and cache_path.exists():
        print(f"Using cached rembg cutout: {cache_path}")
        return Image.open(cache_path).convert("RGBA")

    img = Image.open(src_path).convert("RGBA")
    try:
        from rembg import remove

        print(f"Removing background with rembg: {src_path}")
        cut = remove(
            img,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=6,
        )
    except ImportError:
        model_path = Path.home() / ".u2net" / "u2net.onnx"
        if not model_path.exists():
            raise RuntimeError(
                "Neither rembg nor ~/.u2net/u2net.onnx is available."
            )
        print(f"rembg package not installed; running cached rembg model via OpenCV DNN: {model_path}")
        cut = _remove_bg_u2net_cv2(img, model_path)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cut.save(cache_path)
        print(f"Saved cutout cache: {cache_path}")
    return cut


# ============================================================
# PHOTO -> ASCII CONVERSION
# ============================================================

def convert_to_ascii(
    cutout: Image.Image,
    cols: int = 100,
    aspect: float = 1.92,
    crop_box: tuple[float, float, float, float] | None = None,
    clahe_clip: float = 3.2,
    clahe_grid: int = 6,
    gamma: float = 0.68,
    shadow_lift: float = 28.0,
    sharpen: float = 0.8,
    alpha_thresh: float = 0.45,
    min_fg_char_idx: int = 1,
    contrast_low_pct: float = 2.0,
    contrast_high_pct: float = 98.5,
) -> tuple[list[str], int, int]:
    """
    Convert an RGBA cutout to ASCII lines.
    crop_box: normalized (x0, y0, x1, y1) inside the full image, or None for auto.
    Returns (lines, crop_w, crop_h).
    """
    rgba = np.asarray(cutout)
    h, w, _ = rgba.shape

    if crop_box is None:
        alpha_full = rgba[:, :, 3]
        ys, xs = np.nonzero(alpha_full > 40)
        if len(xs) == 0:
            raise RuntimeError("No subject detected after background removal.")
        sx0, sx1 = xs.min(), xs.max()
        sy0, sy1 = ys.min(), ys.max()
        sh = sy1 - sy0
        sw = sx1 - sx0
        # Default tight head + upper shoulders crop
        cx0 = max(0, int(sx0 + sw * 0.14))
        cx1 = min(w, int(sx1 - sw * 0.14))
        cy0 = max(0, int(sy0 - sh * 0.03))
        cy1 = min(h, int(sy0 + sh * 0.44))
    else:
        cx0 = max(0, int(crop_box[0] * w))
        cy0 = max(0, int(crop_box[1] * h))
        cx1 = min(w, int(crop_box[2] * w))
        cy1 = min(h, int(crop_box[3] * h))

    cropped = rgba[cy0:cy1, cx0:cx1]
    crop_h, crop_w, _ = cropped.shape

    alpha = cropped[:, :, 3].astype(np.float32) / 255.0
    rgb = cropped[:, :, :3]

    # Luminance grayscale (perceptual weights)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    fg_mask = alpha > alpha_thresh
    if not fg_mask.any():
        raise RuntimeError("Crop region contains no foreground pixels.")

    # Fill background with median foreground brightness before CLAHE to avoid halo edges
    med_fg = float(np.median(gray[fg_mask]))
    gray_filled = gray.copy()
    gray_filled[~fg_mask] = med_fg

    # Mild denoise while keeping facial edges sharp
    gray_smooth = cv2.bilateralFilter(gray_filled.astype(np.uint8), d=5, sigmaColor=25, sigmaSpace=25)

    # Boost local contrast with CLAHE
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
    enhanced = clahe.apply(gray_smooth).astype(np.float32)

    # Lift shadows gently with gamma + floor so black hair & jacket stay clearly textured
    fg_vals = enhanced[fg_mask]
    lo = float(np.percentile(fg_vals, contrast_low_pct))
    hi = float(np.percentile(fg_vals, contrast_high_pct))
    norm = np.clip((enhanced - lo) / max(1.0, hi - lo), 0.0, 1.0)

    # Gamma lift (<1 lifts shadows)
    lifted = np.power(norm, gamma)

    # Optional subtle unsharp mask for eyes, nose, lips, jawline, hairline
    if sharpen > 0:
        blur = cv2.GaussianBlur(lifted, (0, 0), sigmaX=1.6)
        lifted = np.clip(lifted + sharpen * (lifted - blur), 0.0, 1.0)

    # Re-normalize & apply shadow lift floor inside foreground
    lifted_255 = np.clip(lifted * (255.0 - shadow_lift) + shadow_lift, 0.0, 255.0)
    lifted_255[~fg_mask] = 0.0

    # Compute rows preserving aspect ratio of monospace cells
    rows = max(1, round(cols * (crop_h / crop_w) / aspect))

    # Resize luminance & alpha with area interpolation (best for downsampling detail)
    small_gray = cv2.resize(lifted_255, (cols, rows), interpolation=cv2.INTER_AREA)
    small_alpha = cv2.resize(alpha, (cols, rows), interpolation=cv2.INTER_AREA)

    # Map to character ramp (dark bg: brighter pixels -> denser characters)
    ramp_len = len(RAMP)
    max_idx = ramp_len - 1
    lines: list[str] = []

    for y in range(rows):
        row_chars = []
        for x in range(cols):
            if small_alpha[y, x] < alpha_thresh:
                row_chars.append(" ")
                continue
            val = small_gray[y, x] / 255.0
            idx = int(round(val * max_idx))
            idx = max(min_fg_char_idx, min(max_idx, idx))
            row_chars.append(RAMP[idx])
        lines.append("".join(row_chars))

    # Trim fully blank top/bottom rows
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    return lines, crop_w, crop_h


# ============================================================
# SVG CARD BUILDER
# ============================================================

def build_svg(lines: list[str], aspect: float = 1.92) -> str:
    cols = max(len(line) for line in lines)
    num_rows = len(lines)

    # Pad every line to exact `cols` width so fixed textLength keeps grid exact
    padded_lines = [line.ljust(cols) for line in lines]

    # Card dimensions
    # Target display width: 850px on GitHub README.
    # Design width: 1120px -> scale factor at 850px is ~0.759x.
    width = 1120
    pad_x = 24
    header_h = 44
    prompt_h = 34
    footer_h = 46

    # Portrait panel ~45% of card width
    portrait_w = 460.0  # 460 / 1120 = 41.1%; with margins/divider ~44.6%
    cell_w = portrait_w / cols
    line_h = cell_w * aspect
    portrait_h = num_rows * line_h

    # Approximate monospace font size matching cell_w (~0.6em advance width)
    ascii_font_size = cell_w / 0.60

    portrait_x = pad_x
    divider_x = portrait_x + portrait_w + 22
    info_x = divider_x + 24
    value_x = info_x + 116
    right_edge = width - pad_x

    # Compute total height of info rows
    info_font_size = 14.2
    header_font_size = 20.0
    row_step = 21.5
    section_gap_before = 12.0
    section_step = 23.0

    total_info_h = 0.0
    for label, _ in PROFILE_SECTIONS:
        if label == "HEADER":
            total_info_h += 42.0
        elif label == "SECTION":
            total_info_h += section_gap_before + section_step
        else:
            total_info_h += row_step

    # Ensure card body accommodates whichever column is taller (no footer overlap!)
    top_content_y = header_h + prompt_h + 12
    body_h = max(portrait_h, total_info_h) + 24.0
    height = int(round(top_content_y + body_h + footer_h))

    portrait_start_y = top_content_y + (body_h - 16.0 - portrait_h) / 2.0
    info_start_y = top_content_y + (body_h - 16.0 - total_info_h) / 2.0 + 18.0

    parts: list[str] = []
    parts.append(
        f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Sumit Soni — Full Stack Developer profile card">
<style>
  .mono {{
    font-family: {FONT_STACK};
  }}
  .ascii {{
    fill: {COLORS["ascii"]};
    font-size: {ascii_font_size:.2f}px;
  }}
  .title {{
    fill: {COLORS["muted"]};
    font-size: 13px;
  }}
  .prompt {{
    fill: {COLORS["text"]};
    font-size: 14px;
  }}
  .name {{
    fill: {COLORS["blue"]};
    font-size: {header_font_size:.1f}px;
    font-weight: 700;
  }}
  .section {{
    fill: {COLORS["blue"]};
    font-size: {info_font_size + 0.5:.1f}px;
    font-weight: 700;
  }}
  .label {{
    fill: {COLORS["green"]};
    font-size: {info_font_size:.1f}px;
    font-weight: 700;
  }}
  .value {{
    fill: {COLORS["text"]};
    font-size: {info_font_size:.1f}px;
  }}
  .value-amber {{
    fill: {COLORS["amber"]};
    font-size: {info_font_size:.1f}px;
  }}
  .value-blue {{
    fill: {COLORS["blue"]};
    font-size: {info_font_size:.1f}px;
  }}
  .footer-text {{
    fill: {COLORS["text"]};
    font-size: 13.5px;
  }}
  .footer-muted {{
    fill: {COLORS["muted"]};
    font-size: 12.5px;
  }}
  .cursor {{
    fill: {COLORS["green"]};
  }}
</style>

<!-- Window frame -->
<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12" fill="{COLORS["bg"]}" stroke="{COLORS["border"]}" stroke-width="2"/>

<!-- Terminal top bar -->
<path d="M 13 1 H {width - 13} A 12 12 0 0 1 {width - 1} 13 V {header_h} H 1 V 13 A 12 12 0 0 1 13 1 Z" fill="{COLORS["header"]}"/>
<line x1="1" y1="{header_h}" x2="{width - 1}" y2="{header_h}" stroke="{COLORS["border"]}" stroke-width="1"/>

<!-- macOS traffic lights -->
<circle cx="24" cy="{header_h / 2:.0f}" r="6.5" fill="{COLORS["dot_red"]}"/>
<circle cx="46" cy="{header_h / 2:.0f}" r="6.5" fill="{COLORS["dot_yellow"]}"/>
<circle cx="68" cy="{header_h / 2:.0f}" r="6.5" fill="{COLORS["dot_green"]}"/>

<!-- Window title -->
<text x="{width / 2:.0f}" y="{header_h / 2 + 4.5:.1f}" text-anchor="middle" class="mono title">{escape(TITLE)}</text>

<!-- Top command prompt -->
<text x="{pad_x}" y="{header_h + 25}" class="mono prompt" xml:space="preserve"><tspan fill="{COLORS["green"]}" font-weight="700">➜</tspan> <tspan fill="{COLORS["blue"]}">~</tspan> neofetch --profile</text>

<!-- Subtle vertical divider between portrait and info -->
<line x1="{divider_x:.1f}" y1="{top_content_y - 2:.1f}" x2="{divider_x:.1f}" y2="{top_content_y + body_h - 12:.1f}" stroke="{COLORS["divider"]}" stroke-width="1"/>

<!-- ASCII Portrait ({cols}x{num_rows}) -->
<g aria-label="ASCII portrait of Sumit Soni">'''
    )

    for i, line in enumerate(padded_lines):
        y = portrait_start_y + (i + 0.82) * line_h
        safe = escape(line)
        parts.append(
            f'  <text x="{portrait_x}" y="{y:.2f}" class="mono ascii" xml:space="preserve" '
            f'textLength="{portrait_w:.1f}" lengthAdjust="spacingAndGlyphs">{safe}</text>'
        )

    parts.append("</g>\n\n<!-- Profile info -->")

    cy = info_start_y
    for label, value in PROFILE_SECTIONS:
        if label == "HEADER":
            parts.append(
                f'<text x="{info_x:.1f}" y="{cy:.1f}" class="mono name" xml:space="preserve">{escape(value)}</text>'
            )
            cy += 11.0
            parts.append(
                f'<line x1="{info_x:.1f}" y1="{cy:.1f}" x2="{right_edge}" y2="{cy:.1f}" stroke="{COLORS["border"]}" stroke-width="1"/>'
            )
            cy += 27.0
        elif label == "SECTION":
            cy += section_gap_before
            parts.append(
                f'<text x="{info_x:.1f}" y="{cy:.1f}" class="mono section" xml:space="preserve">{escape(value)}</text>'
            )
            cy += section_step
        else:
            val_class = "value"
            if label in ("SecureMail", "CareConnect", "CryptoEvo"):
                val_class = "value-amber"
            elif label in ("GitHub", "LinkedIn"):
                val_class = "value-blue"

            parts.append(
                f'<text x="{info_x:.1f}" y="{cy:.1f}" class="mono label" xml:space="preserve">{escape(label)}</text>'
            )
            parts.append(
                f'<text x="{value_x:.1f}" y="{cy:.1f}" class="mono {val_class}" xml:space="preserve">{escape(value)}</text>'
            )
            cy += row_step

    footer_line_y = height - footer_h
    footer_text_y = height - 18
    parts.append(
        f'''
<!-- Footer -->
<line x1="1" y1="{footer_line_y:.0f}" x2="{width - 1}" y2="{footer_line_y:.0f}" stroke="{COLORS["divider"]}" stroke-width="1"/>
<text x="{pad_x}" y="{footer_text_y}" class="mono footer-text" xml:space="preserve"><tspan fill="{COLORS["green"]}" font-weight="700">➜</tspan> <tspan fill="{COLORS["blue"]}">~</tspan> {escape(FOOTER_LEFT)} <tspan class="cursor">█</tspan></text>
<text x="{right_edge}" y="{footer_text_y}" text-anchor="end" class="mono footer-muted" xml:space="preserve">{escape(FOOTER_RIGHT)}</text>
</svg>'''
    )

    return "\n".join(parts)


# ============================================================
# RENDER SVG -> PNG WITH PLAYWRIGHT
# ============================================================

def render_svg_to_png(svg_path: Path, png_path: Path, display_width: int = 850) -> None:
    from playwright.sync_api import sync_playwright

    svg_text = svg_path.read_text(encoding="utf-8")
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {{
    margin: 0;
    padding: 16px;
    background: #010409;
    display: inline-block;
  }}
  svg {{
    width: {display_width}px;
    height: auto;
    display: block;
  }}
</style>
</head>
<body>
{svg_text}
</body>
</html>"""

    png_path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": display_width + 64, "height": 900}, device_scale_factor=2)
        page.set_content(html, wait_until="load")
        page.locator("svg").screenshot(path=str(png_path))
        browser.close()
    print(f"Rendered PNG preview ({display_width}px @2x): {png_path}")


# ============================================================
# CLI ENTRYPOINT
# ============================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("photo.png"))
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--out-svg", type=Path, default=Path("profile.svg"))
    ap.add_argument("--out-txt", type=Path, default=Path("portrait.txt"))
    ap.add_argument("--out-png", type=Path, default=None)
    ap.add_argument("--cols", type=int, default=100)
    ap.add_argument("--aspect", type=float, default=1.92)
    ap.add_argument("--crop", type=str, default=None, help="x0,y0,x1,y1 normalized 0..1")
    ap.add_argument("--clahe-clip", type=float, default=3.2)
    ap.add_argument("--clahe-grid", type=int, default=6)
    ap.add_argument("--gamma", type=float, default=0.68)
    ap.add_argument("--shadow-lift", type=float, default=28.0)
    ap.add_argument("--sharpen", type=float, default=0.8)
    ap.add_argument("--min-fg-idx", type=int, default=1)
    ap.add_argument("--display-width", type=int, default=850)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    crop_box = None
    if args.crop:
        vals = [float(v) for v in args.crop.split(",")]
        assert len(vals) == 4, "--crop must be x0,y0,x1,y1"
        crop_box = (vals[0], vals[1], vals[2], vals[3])

    cutout = get_cutout(args.src, args.cache)
    lines, cw, ch = convert_to_ascii(
        cutout,
        cols=args.cols,
        aspect=args.aspect,
        crop_box=crop_box,
        clahe_clip=args.clahe_clip,
        clahe_grid=args.clahe_grid,
        gamma=args.gamma,
        shadow_lift=args.shadow_lift,
        sharpen=args.sharpen,
        min_fg_char_idx=args.min_fg_idx,
    )
    print(f"Crop: {cw}x{ch} -> ASCII: {args.cols}x{len(lines)}")

    args.out_txt.write_text("\n".join(lines), encoding="utf-8")
    svg_text = build_svg(lines, aspect=args.aspect)
    args.out_svg.write_text(svg_text, encoding="utf-8")
    print(f"Wrote {args.out_svg} ({len(svg_text)} bytes)")

    if args.out_png:
        render_svg_to_png(args.out_svg, args.out_png, display_width=args.display_width)


if __name__ == "__main__":
    main()
