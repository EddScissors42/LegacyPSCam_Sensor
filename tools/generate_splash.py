"""
Generates the pictures of the loading window: the gray logo and "Loading..." shown by
`ui/loading_window.py` (assets/icons/loading.png) and the PyInstaller boot splash of the one-file .exe (assets/icons/splash.png,
also rendered during the build by packaging/legacy_pscam_sensor.spec). `--icon` also rebuilds app_icon.ico.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont


def _lerp_rgb(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * t)),
        int(round(c0[1] + (c1[1] - c0[1]) * t)),
        int(round(c0[2] + (c1[2] - c0[2]) * t)),
    )


def _draw_vertical_gradient(
    img: Image.Image,
    box: tuple[int, int, int, int],
    top_col: tuple[int, int, int],
    bot_col: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    height = max(1, y1 - y0)
    draw = ImageDraw.Draw(img)
    for y in range(y0, y1):
        t = (y - y0) / float(max(1, height - 1))
        draw.line([(x0, y), (x1 - 1, y)], fill=_lerp_rgb(top_col, bot_col, t))


def render_app_icon_badge(size: int, radius: Optional[int] = None) -> Image.Image:
    """Renders the PlayStation Blue gradient rounded badge with crisp white PS4 Camera silhouette."""
    eff_radius = int(round(size * 0.24)) if radius is None else int(radius)
    badge = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    grad = Image.new("RGB", (size, size), (0, 82, 180))
    _draw_vertical_gradient(grad, (0, 0, size, size), (0, 108, 224), (0, 62, 150))

    mask = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle([0, 0, size - 1, size - 1], radius=eff_radius, fill=255)
    badge.paste(grad, (0, 0), mask)

    # Subtle glossy inner rim highlight
    hi = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    hdraw = ImageDraw.Draw(hi)
    rim_pad = max(1, size // 64)
    hdraw.rounded_rectangle(
        [rim_pad, rim_pad, size - 1 - rim_pad, size - 1 - rim_pad],
        radius=max(2, eff_radius - rim_pad),
        outline=(255, 255, 255, 48),
        width=max(1, size // 56),
    )
    badge = Image.alpha_composite(badge, hi)

    # Crisp vector PlayStation 4 Camera silhouette
    d = ImageDraw.Draw(badge)
    bar_w = int(size * 0.66)
    bar_h = int(size * 0.25)
    bx0 = (size - bar_w) // 2
    by0 = int(size * 0.32)
    bx1 = bx0 + bar_w
    by1 = by0 + bar_h
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=max(3, bar_h // 4), fill=(255, 255, 255, 255))

    # Dual stereo OV9713 lenses (outer dark-blue ring + inner crisp white pupil)
    cy = (by0 + by1) // 2
    outer_r = int(bar_h * 0.36)
    inner_r = max(2, int(bar_h * 0.16))
    for lx in (bx0 + int(bar_w * 0.24), bx0 + int(bar_w * 0.76)):
        d.ellipse(
            [lx - outer_r, cy - outer_r, lx + outer_r, cy + outer_r],
            fill=(0, 74, 173, 255),
        )
        d.ellipse(
            [lx - inner_r, cy - inner_r, lx + inner_r, cy + inner_r],
            fill=(255, 255, 255, 255),
        )

    # PlayStation 4 Camera stand pill underneath
    stand_w = int(bar_w * 0.32)
    stand_h = max(3, int(size * 0.068))
    sx0 = (size - stand_w) // 2
    sy0 = by1 + max(3, int(size * 0.075))
    d.rounded_rectangle(
        [sx0, sy0, sx0 + stand_w, sy0 + stand_h],
        radius=stand_h // 2,
        fill=(255, 255, 255, 235),
    )

    return badge


def generate_app_icon(output_path: Optional[Path] = None) -> Path:
    """Generates the multi-resolution Windows app icon (assets/icons/app_icon.ico)."""
    base_dir = Path(__file__).resolve().parent.parent
    out_file = Path(output_path) if output_path is not None else (base_dir / "assets" / "icons" / "app_icon.ico")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Render at 1024x1024 with slight outer margin (4%) so Windows taskbar/Explorer framing looks crisp
    canvas_sz = 1024
    margin = int(canvas_sz * 0.04)
    badge = render_app_icon_badge(canvas_sz - margin * 2)
    master = Image.new("RGBA", (canvas_sz, canvas_sz), (0, 0, 0, 0))
    master.alpha_composite(badge, (margin, margin))

    ico_sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
    master.save(str(out_file), format="ICO", sizes=ico_sizes)
    return out_file


WINDOW_SIZE = (960, 640)          # inside of the main window (ui/loading_window.py)
LOADING_TEXT = "Loading..."
LOGO_WIDTH = 150
TEXT_GAP = 30
TEXT_PX = 16
LOGO_RGB = (190, 193, 199)
TEXT_RGB = (142, 142, 147)
LOADING_SCALE = 4                 # loading.png holds 4 pixels per window pixel, for high-DPI screens


def render_loading_logo(width: int) -> Image.Image:
    """The app icon's PS4 Camera alone, in gray on a transparent background."""
    ss = 4
    w = width * ss
    bar_h = int(w * 0.379)
    gap, stand_h, stand_w = int(w * 0.114), int(w * 0.103), int(w * 0.32)
    alpha = Image.new("L", (w, bar_h + gap + stand_h), 0)
    d = ImageDraw.Draw(alpha)
    d.rounded_rectangle([0, 0, w - 1, bar_h - 1], radius=bar_h // 4, fill=255)
    cy, outer_r, inner_r = bar_h // 2, int(bar_h * 0.36), int(bar_h * 0.16)
    for lx in (int(w * 0.24), int(w * 0.76)):
        d.ellipse([lx - outer_r, cy - outer_r, lx + outer_r, cy + outer_r], fill=0)
        d.ellipse([lx - inner_r, cy - inner_r, lx + inner_r, cy + inner_r], fill=255)
    sx0, sy0 = (w - stand_w) // 2, bar_h + gap
    d.rounded_rectangle([sx0, sy0, sx0 + stand_w, sy0 + stand_h - 1], radius=stand_h // 2, fill=255)
    alpha = alpha.resize((width, round(alpha.height / ss)), Image.Resampling.LANCZOS)
    logo = Image.new("RGBA", alpha.size, (*LOGO_RGB, 0))
    logo.putalpha(alpha)
    return logo


def render_loading_picture(scale: int = LOADING_SCALE) -> Image.Image:
    """The gray logo with "Loading..." under it, on a transparent background."""
    logo = render_loading_logo(LOGO_WIDTH * scale)
    img = Image.new("RGBA", (logo.width, logo.height + int((TEXT_GAP + TEXT_PX * 1.5) * scale)), (*TEXT_RGB, 0))
    img.paste(logo, (0, 0))
    font_path = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "InterTight-VariableFont_wght.ttf"
    font = ImageFont.truetype(str(font_path), TEXT_PX * scale) if font_path.is_file() else ImageFont.load_default()
    text_y = logo.height + int((TEXT_GAP + TEXT_PX / 2.0) * scale)
    ImageDraw.Draw(img).text((img.width // 2, text_y), LOADING_TEXT, font=font, fill=(*TEXT_RGB, 255), anchor="mm")
    return img


def generate_loading_picture(output_path: Optional[Path] = None) -> Path:
    """Writes assets/icons/loading.png, the picture shown by ui/loading_window.py."""
    base_dir = Path(__file__).resolve().parent.parent
    out_file = Path(output_path) if output_path is not None else (base_dir / "assets" / "icons" / "loading.png")
    render_loading_picture().save(str(out_file), format="PNG", optimize=True)
    return out_file


def generate_splash(output_path: Optional[Path] = None) -> Path:
    """Renders the inside of the loading window (white, 960x640) for the PyInstaller boot splash."""
    base_dir = Path(__file__).resolve().parent.parent
    out_file = Path(output_path) if output_path is not None else (base_dir / "assets" / "icons" / "splash.png")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    picture = render_loading_picture()
    w, h = WINDOW_SIZE[0] * LOADING_SCALE, WINDOW_SIZE[1] * LOADING_SCALE
    img = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    img.alpha_composite(picture, ((w - picture.width) // 2, (h - picture.height) // 2))
    img.convert("RGB").resize(WINDOW_SIZE, Image.Resampling.LANCZOS).save(str(out_file), format="PNG", optimize=True)
    return out_file


if __name__ == "__main__":
    p = generate_splash()
    print(f"[SPLASH] Generated {p}")
    print(f"[LOADING] Generated {generate_loading_picture()}")
    if "--icon" in sys.argv:
        ico = generate_app_icon()
        print(f"[ICON] Generated {ico}")
