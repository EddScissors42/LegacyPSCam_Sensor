"""
Generates the PyInstaller native boot splash screen (assets/icons/splash.png)
dynamically synchronized with `version.py` (`APP_NAME` and `VERSION_STRING`).
Called automatically during PyInstaller builds (`legacy_pscam_sensor.spec`)
so the splash screen version never drifts out of sync with releases.
"""
from __future__ import annotations

import math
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


def _draw_horizontal_gradient(
    img: Image.Image,
    box: tuple[int, int, int, int],
    stops: list[tuple[float, tuple[int, int, int]]],
) -> None:
    """Draws a smooth multi-stop horizontal RGB gradient inside `box` (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    width = max(1, x1 - x0)
    draw = ImageDraw.Draw(img)
    for x in range(x0, x1):
        t = (x - x0) / float(max(1, width - 1))
        col = stops[-1][1]
        for i in range(len(stops) - 1):
            p0, c0 = stops[i]
            p1, c1 = stops[i + 1]
            if p0 <= t <= p1:
                local_t = (t - p0) / max(1e-6, (p1 - p0))
                col = _lerp_rgb(c0, c1, local_t)
                break
        draw.line([(x, y0), (x, y1 - 1)], fill=col)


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


def _render_pscam_badge(size: int, radius: int) -> Image.Image:
    """Renders a PlayStation Blue gradient rounded badge containing the crisp white PS4 Camera icon."""
    badge = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    grad = Image.new("RGB", (size, size), (0, 82, 180))
    # Diagonal-like vertical gradient matching app's PlayStation Blue
    _draw_vertical_gradient(grad, (0, 0, size, size), (0, 108, 224), (0, 62, 150))

    mask = Image.new("L", (size, size), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    badge.paste(grad, (0, 0), mask)

    # Subtle glossy top highlight inside the badge
    hi = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    hdraw = ImageDraw.Draw(hi)
    hdraw.rounded_rectangle(
        [2, 2, size - 3, size - 3],
        radius=max(2, radius - 2),
        outline=(255, 255, 255, 48),
        width=max(2, size // 56),
    )
    badge = Image.alpha_composite(badge, hi)

    # Crisp 3x-supersampled vector PlayStation 4 Camera silhouette (matches app icon aesthetic)
    d = ImageDraw.Draw(badge)
    bar_w = int(size * 0.66)
    bar_h = int(size * 0.25)
    bx0 = (size - bar_w) // 2
    by0 = int(size * 0.32)
    bx1 = bx0 + bar_w
    by1 = by0 + bar_h
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=max(4, bar_h // 4), fill=(255, 255, 255, 255))

    # Dual stereo OV9713 lenses (outer dark-blue ring + inner crisp white pupil)
    cy = (by0 + by1) // 2
    outer_r = int(bar_h * 0.36)
    inner_r = max(3, int(bar_h * 0.16))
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
    stand_h = max(4, int(size * 0.068))
    sx0 = (size - stand_w) // 2
    sy0 = by1 + max(4, int(size * 0.075))
    d.rounded_rectangle(
        [sx0, sy0, sx0 + stand_w, sy0 + stand_h],
        radius=stand_h // 2,
        fill=(255, 255, 255, 235),
    )

    return badge


def generate_splash(
    output_path: Optional[Path] = None,
    app_name: Optional[str] = None,
    version_text: Optional[str] = None,
) -> Path:
    """Renders the 500x220 Modern Light Card PlayStation Blue splash screen PNG."""
    base_dir = Path(__file__).resolve().parent.parent
    if str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))

    import version as ver_mod

    title_str = app_name or ver_mod.APP_NAME
    ver_str = version_text or ver_mod.VERSION_STRING
    subtitle_str = "Hold on... and warm up!"
    footer_str = "Motion Sensor for Just Dance PC"
    out_file = Path(output_path) if output_path is not None else (base_dir / "assets" / "icons" / "splash.png")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # 3x supersampling for razor-sharp typography, rounded cards, and icons
    scale = 3
    out_w, out_h = 500, 220
    w, h = out_w * scale, out_h * scale

    # 1. Soft Apple/PlayStation light neutral canvas (#F5F5F7 -> #EEF3FA)
    base_rgb = Image.new("RGB", (w, h), (245, 245, 247))
    _draw_vertical_gradient(base_rgb, (0, 0, w, h), (248, 250, 253), (239, 243, 250))
    img = base_rgb.convert("RGBA")

    # 2. Subtle PlayStation Blue ambient glow + concentric motion arcs in top-right corner
    glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow_layer)
    gx, gy = int(w * 0.90), int(h * 0.14)
    for step in range(18, 0, -1):
        frac = step / 18.0
        rad = int(170 * scale * frac)
        alpha = int(round(10 * (1.0 - frac) ** 1.6))
        if alpha > 0:
            gdraw.ellipse([gx - rad, gy - rad, gx + rad, gy + rad], fill=(0, 112, 209, alpha))
    for r_px, a_arc in ((78, 22), (118, 14), (158, 9)):
        rr = r_px * scale
        gdraw.ellipse(
            [gx - rr, gy - rr, gx + rr, gy + rr],
            outline=(0, 82, 180, a_arc),
            width=max(1, int(1.2 * scale)),
        )
    img = Image.alpha_composite(img, glow_layer)

    # 3. Elevated Crisp White Main Card (#FFFFFF with subtle shadow + hairline #E2E8F0 border)
    pad_x = 18 * scale
    card_top = 20 * scale
    card_bot = h - 46 * scale
    card_r = 14 * scale

    shadow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer)
    for off, alpha in ((5, 8), (3, 12), (1, 16)):
        o = off * scale
        sdraw.rounded_rectangle(
            [pad_x, card_top + o, w - pad_x, card_bot + o],
            radius=card_r,
            fill=(15, 23, 42, alpha),
        )
    img = Image.alpha_composite(img, shadow_layer)

    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [pad_x, card_top, w - pad_x, card_bot],
        radius=card_r,
        fill=(255, 255, 255, 255),
        outline=(226, 232, 240, 255),
        width=1 * scale,
    )

    # 4. Top PlayStation Blue -> Electric Cyan accent bar (4 px)
    bar_h = 4 * scale
    bar_img = Image.new("RGB", (w, bar_h), (0, 82, 180))
    _draw_horizontal_gradient(
        bar_img,
        (0, 0, w, bar_h),
        [
            (0.0, (0, 51, 119)),
            (0.45, (0, 82, 180)),
            (0.80, (0, 130, 243)),
            (1.0, (56, 189, 248)),
        ],
    )
    img.paste(bar_img.convert("RGBA"), (0, 0))

    # 5. PlayStation Blue Icon Badge on left side of the card
    badge_size = 64 * scale
    badge_radius = 16 * scale
    badge_img = _render_pscam_badge(badge_size, badge_radius)

    card_mid_y = (card_top + card_bot) // 2
    badge_x = pad_x + 24 * scale
    badge_y = card_mid_y - badge_size // 2
    img.alpha_composite(badge_img, (badge_x, badge_y))

    # 6. Typography (bundled Kanit + DM Sans / Inter Tight)
    fonts_dir = base_dir / "assets" / "fonts"
    kanit_bold = fonts_dir / "Kanit-Bold.ttf"
    kanit_semi = fonts_dir / "Kanit-SemiBold.ttf"
    dm_sans = fonts_dir / "DMSans.ttf"
    inter_path = fonts_dir / "InterTight-VariableFont_wght.ttf"

    def _load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
        if dm_sans.is_file():
            return ImageFont.truetype(str(dm_sans), size)
        if inter_path.is_file():
            return ImageFont.truetype(str(inter_path), size)
        return ImageFont.load_default()

    font_title = _load_font(kanit_bold, 29 * scale)
    font_sub = _load_font(dm_sans, 14 * scale)
    font_footer = _load_font(dm_sans, 11 * scale)
    font_ver = _load_font(kanit_semi, 11 * scale)

    draw = ImageDraw.Draw(img)
    text_x = badge_x + badge_size + 20 * scale

    tb = draw.textbbox((0, 0), title_str, font=font_title)
    th = tb[3] - tb[1]
    sb = draw.textbbox((0, 0), subtitle_str, font=font_sub)
    sh = sb[3] - sb[1]
    gap_y = 8 * scale
    block_h = th + gap_y + sh
    block_y0 = card_mid_y - block_h // 2 - int(2 * scale)

    # Brand title in PlayStation Blue (#0052B4)
    draw.text((text_x - tb[0], block_y0 - tb[1]), title_str, font=font_title, fill=(0, 82, 180, 255))

    # Subtitle ("Hold on... and warm up!") in Apple HIG muted slate (#6E6E73)
    draw.text(
        (text_x - sb[0], block_y0 + th + gap_y - sb[1]),
        subtitle_str,
        font=font_sub,
        fill=(110, 110, 115, 255),
    )

    # 7. Clean bottom metadata row: subtle blue status dot + tagline (left) & version pill (right)
    footer_mid_y = (card_bot + h) // 2
    dot_r = int(math.ceil(3.2 * scale))
    dot_cx = pad_x + 6 * scale
    draw.ellipse(
        [dot_cx - dot_r, footer_mid_y - dot_r, dot_cx + dot_r, footer_mid_y + dot_r],
        fill=(0, 112, 209, 255),
    )

    fb = draw.textbbox((0, 0), footer_str, font=font_footer)
    fh = fb[3] - fb[1]
    draw.text(
        (dot_cx + dot_r + 8 * scale - fb[0], footer_mid_y - fh // 2 - fb[1]),
        footer_str,
        font=font_footer,
        fill=(110, 110, 115, 255),
    )

    # Version pill badge (matches app's soft blue tint pill #EDF4FF / #BFDBFE)
    vb = draw.textbbox((0, 0), ver_str, font=font_ver)
    vw, vh = vb[2] - vb[0], vb[3] - vb[1]
    pill_px = 10 * scale
    pill_py = 4 * scale
    pill_w = vw + pill_px * 2
    pill_h = vh + pill_py * 2
    pill_x1 = w - pad_x
    pill_x0 = pill_x1 - pill_w
    pill_y0 = footer_mid_y - pill_h // 2
    pill_y1 = pill_y0 + pill_h
    draw.rounded_rectangle(
        [pill_x0, pill_y0, pill_x1, pill_y1],
        radius=pill_h // 2,
        fill=(237, 244, 255, 255),
        outline=(191, 219, 254, 255),
        width=1 * scale,
    )
    draw.text(
        (pill_x0 + pill_px - vb[0], pill_y0 + pill_py - vb[1]),
        ver_str,
        font=font_ver,
        fill=(0, 82, 180, 255),
    )

    # Crisp outer window hairline border (#D2D2D7)
    draw.rectangle([0, 0, w - 1, h - 1], outline=(210, 210, 215, 255), width=1 * scale)

    final_img = img.convert("RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)
    final_img.save(str(out_file), format="PNG", optimize=True)
    return out_file


if __name__ == "__main__":
    p = generate_splash()
    print(f"[SPLASH] Generated {p}")
