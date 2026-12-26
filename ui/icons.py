"""
High-Resolution Anti-Aliased Icon and Pill Generators for Legacy PSCam Sensor UI.
Renders supersampled Pillow graphics for sidebar navigation, top tabs, and rounded buttons
for Qt 6 / PySide6.
Loads custom user SVG icons for 'settings' (Video Settings) and 'trackingicon' (Tracking) with vector fallback.
"""
import math
from pathlib import Path
from PIL import Image, ImageDraw


def make_pill_image(w: int, h: int, fill, outline=None, radius: int = 12):
    """Generates an anti-aliased rounded rectangle pill PIL.Image."""
    scale = 4
    img = Image.new("RGBA", (w * scale, h * scale), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(
        [2 * scale, 2 * scale, w * scale - 3 * scale, h * scale - 3 * scale],
        radius=radius * scale,
        fill=fill,
        outline=outline,
        width=1 * scale
    )
    return img.resize((w, h), Image.Resampling.LANCZOS)


def load_pscam_file_icon(png_path: Path, target_box=(38, 26), color=(255, 255, 255), scale: int = 4):
    """
    Loads user-provided IconePSCAMERA.png, converts dark background to transparent alpha,
    recolors the icon graphic to the target color, and scales it into target_box * scale.
    """
    if not png_path or not png_path.exists():
        return None
    try:
        import numpy as np
        im = Image.open(png_path).convert("RGBA")
        arr = np.array(im)
        # Compute luminance of RGB to isolate the white camera graphic from the dark background
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        # Smooth alpha mapping (threshold dark noise at 15, full opacity at 180)
        alpha = np.clip((lum - 15) / (180 - 15) * 255, 0, 255).astype(np.uint8)

        out_arr = np.zeros_like(arr)
        out_arr[:, :, 0] = color[0]
        out_arr[:, :, 1] = color[1]
        out_arr[:, :, 2] = color[2]
        out_arr[:, :, 3] = alpha

        colored_im = Image.fromarray(out_arr, "RGBA")
        bbox = colored_im.getbbox()
        if not bbox:
            return None
        cropped = colored_im.crop(bbox)

        # Scale proportionally to fit within scaled target box
        bw, bh = target_box[0] * scale, target_box[1] * scale
        fit_scale = min(bw / cropped.width, bh / cropped.height)
        new_w = max(1, int(cropped.width * fit_scale))
        new_h = max(1, int(cropped.height * fit_scale))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        canvas.paste(resized, ((bw - new_w) // 2, (bh - new_h) // 2))
        return canvas
    except Exception as e:
        print(f"[WARN] Failed to process IconePSCAMERA.png: {e}")
        return None


def load_ds4_file_icon(img_path: Path, target_box=(38, 26), color=(255, 255, 255), scale: int = 4):
    """
    Loads officialdualshock.png (or dualshock4.jpg), isolates graphic to transparent alpha,
    recolors the controller graphic to target color, and scales it into target_box * scale.
    """
    if not img_path or not Path(img_path).exists():
        return None
    try:
        import numpy as np
        im = Image.open(img_path).convert("RGBA")
        arr = np.array(im)
        corner_lum = 0.299 * arr[0, 0, 0] + 0.587 * arr[0, 0, 1] + 0.114 * arr[0, 0, 2]
        if corner_lum < 100:
            # Dark background (officialdualshock.png)
            lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            alpha = np.clip((lum - 15) / (180 - 15) * 255, 0, 255).astype(np.uint8)
        else:
            # Light background (dualshock4.jpg)
            gray = np.array(im.convert("L"))
            inv = 255 - gray
            alpha = np.clip((inv.astype(float) - 15) / (180 - 15) * 255, 0, 255).astype(np.uint8)

        out_arr = np.zeros_like(arr)
        out_arr[:, :, 0] = color[0]
        out_arr[:, :, 1] = color[1]
        out_arr[:, :, 2] = color[2]
        out_arr[:, :, 3] = alpha

        colored_im = Image.fromarray(out_arr, "RGBA")
        bbox = colored_im.getbbox()
        if not bbox:
            return None
        cropped = colored_im.crop(bbox)

        bw, bh = target_box[0] * scale, target_box[1] * scale
        fit_scale = min(bw / cropped.width, bh / cropped.height) * 0.78
        new_w = max(1, int(cropped.width * fit_scale))
        new_h = max(1, int(cropped.height * fit_scale))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        canvas.paste(resized, ((bw - new_w) // 2, (bh - new_h) // 2))
        return canvas
    except Exception as e:
        print(f"[WARN] Failed to process {img_path}: {e}")
        return None


def generate_ds4_icons_pil(target_box=(38, 26), scale: int = 4, dark_mode: bool = False):
    """
    Renders supersampled PIL.Image RGBA icons for the DualShock 4 sidebar navigation card.
    Loads officialdualshock.png with vector/jpg fallback.
    Returns (pil_ds4_act, pil_ds4_inact) rendered at target_box * scale.
    """
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir.parent / "assets" / "icons" / "device_dualshock4.png",
        base_dir.parent / "assets" / "icons" / "officialdualshock.png",
        base_dir / "assets" / "icons" / "device_dualshock4.png",
    ]
    img_path = next((p for p in candidates if p.exists()), None)

    inact_rgb = (124, 179, 255) if dark_mode else (0, 67, 156)
    ds4_act = load_ds4_file_icon(img_path, target_box=target_box, color=(255, 255, 255), scale=scale)
    ds4_inact = load_ds4_file_icon(img_path, target_box=target_box, color=inact_rgb, scale=scale)

    if ds4_act is None or ds4_inact is None:
        w, h = target_box[0] * scale, target_box[1] * scale

        def make_gamepad(col):
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            # Controller body pill
            d.rounded_rectangle([int(w * 0.16), int(h * 0.24), int(w * 0.84), int(h * 0.72)],
                                radius=int(5 * scale), fill=col)
            # Left grip
            d.rounded_rectangle([int(w * 0.16), int(h * 0.42), int(w * 0.36), int(h * 0.88)],
                                radius=int(3 * scale), fill=col)
            # Right grip
            d.rounded_rectangle([int(w * 0.64), int(h * 0.42), int(w * 0.84), int(h * 0.88)],
                                radius=int(3 * scale), fill=col)
            return img

        if ds4_act is None:
            ds4_act = make_gamepad((255, 255, 255, 255))
        if ds4_inact is None:
            ds4_inact = make_gamepad((*inact_rgb, 255))

    return ds4_act, ds4_inact


def generate_controller_tab_icon_pil(size=(18, 18), scale: int = 4, dark_mode: bool = False):
    """
    Renders supersampled PIL.Image RGBA icons for the 'Controller Settings' top navigation tab.
    Loads controller.svg with vector fallback.
    Returns (ctrl_act, ctrl_inact).
    """
    base_dir = Path(__file__).resolve().parent
    svg_candidates = [
        base_dir.parent / "assets" / "icons" / "tab_controller.svg",
        base_dir.parent / "assets" / "icons" / "controller.svg",
        base_dir / "assets" / "icons" / "tab_controller.svg",
    ]
    svg_path = next((p for p in svg_candidates if p.exists()), None)

    act_hex = "#F2F4F8" if dark_mode else "#0F172A"
    inact_hex = "#9BA3B4" if dark_mode else "#64748B"
    ctrl_act = render_svg_icon_pil(svg_path, size=size, color_hex=act_hex, scale=scale)
    ctrl_inact = render_svg_icon_pil(svg_path, size=size, color_hex=inact_hex, scale=scale)

    if ctrl_act is None or ctrl_inact is None:
        w, h = size[0] * scale, size[1] * scale

        def make_tab_gamepad(col):
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            d.rounded_rectangle([int(w * 0.08), int(h * 0.22), int(w * 0.92), int(h * 0.78)],
                                radius=int(3 * scale), fill=col)
            return img

        if ctrl_act is None:
            ctrl_act = make_tab_gamepad((242, 244, 248, 255) if dark_mode else (15, 23, 42, 255))
        if ctrl_inact is None:
            ctrl_inact = make_tab_gamepad((155, 163, 180, 255) if dark_mode else (100, 116, 139, 255))

    return ctrl_act, ctrl_inact


def generate_phone_tab_icon_pil(size=(18, 18), scale: int = 4, dark_mode: bool = False):
    """
    Renders supersampled PIL.Image RGBA icons for the 'Phone' top navigation tab (WebApp mode).
    Uses the same active/inactive ink colors as other top navigation tabs so it stays crisp
    on both Light and Dark mode tab pills.
    Returns (phone_tab_act, phone_tab_inact).
    """
    base_dir = Path(__file__).resolve().parent
    svg_candidates = [
        base_dir.parent / "assets" / "icons" / "device_phone.svg",
        base_dir.parent / "assets" / "icons" / "phone.svg",
        base_dir / "assets" / "icons" / "device_phone.svg",
    ]
    svg_path = next((p for p in svg_candidates if p.exists()), None)

    act_hex = "#F2F4F8" if dark_mode else "#0F172A"
    inact_hex = "#9BA3B4" if dark_mode else "#64748B"
    ph_act = render_svg_icon_pil(svg_path, size=size, color_hex=act_hex, scale=scale) if svg_path else None
    ph_inact = render_svg_icon_pil(svg_path, size=size, color_hex=inact_hex, scale=scale) if svg_path else None

    if ph_act is None or ph_inact is None:
        w, h = size[0] * scale, size[1] * scale

        def make_tab_phone(col):
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            lw = max(1, int(1.6 * scale))
            d.rounded_rectangle(
                [int(w * 0.24), int(h * 0.08), int(w * 0.76), int(h * 0.92)],
                radius=int(2.6 * scale),
                outline=col,
                width=lw,
            )
            d.line(
                [(int(w * 0.42), int(h * 0.80)), (int(w * 0.58), int(h * 0.80))],
                fill=col,
                width=lw,
            )
            return img

        if ph_act is None:
            ph_act = make_tab_phone((242, 244, 248, 255) if dark_mode else (15, 23, 42, 255))
        if ph_inact is None:
            ph_inact = make_tab_phone((155, 163, 180, 255) if dark_mode else (100, 116, 139, 255))

    return ph_act, ph_inact


def generate_calibration_tab_icon_pil(size=(18, 18), scale: int = 4, dark_mode: bool = False):
    """
    Renders supersampled PIL.Image RGBA icons for the 'Calibration' top navigation tab.
    Draws a crisp minimalist 4-corner frame + center reticle matching the PlayStation tab style.
    Returns (calib_tab_act, calib_tab_inact).
    """
    w, h = size[0] * scale, size[1] * scale
    act_col = (242, 244, 248, 255) if dark_mode else (15, 23, 42, 255)
    inact_col = (155, 163, 180, 255) if dark_mode else (100, 116, 139, 255)

    def _draw_reticle(col):
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        lw = max(1, int(1.6 * scale))
        m = int(w * 0.14)
        arm = int(w * 0.22)
        # 4 corner brackets
        d.line([(m, m + arm), (m, m), (m + arm, m)], fill=col, width=lw, joint="curve")
        d.line([(w - m - arm, m), (w - m, m), (w - m, m + arm)], fill=col, width=lw, joint="curve")
        d.line([(m, h - m - arm), (m, h - m), (m + arm, h - m)], fill=col, width=lw, joint="curve")
        d.line([(w - m - arm, h - m), (w - m, h - m), (w - m, h - m - arm)], fill=col, width=lw, joint="curve")
        # Center dot
        cx, cy = w // 2, h // 2
        r = max(2, int(2.1 * scale))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        return img

    return _draw_reticle(act_col), _draw_reticle(inact_col)


def generate_icons_pil(target_box=(38, 26), scale: int = 4, dark_mode: bool = False):
    """
    Renders supersampled PIL.Image RGBA icons for the sidebar navigation:
    1. PlayStation 4 Camera (loaded from assets/icons/IconePSCAMERA.png with vector fallback).
    2. Generic round Webcam (circular head with lens aperture and stand).
    Returns (pil_ps_act, pil_ps_inact, pil_web_act, pil_web_inact) rendered at target_box * scale.
    """
    base_dir = Path(__file__).resolve().parent
    png_candidates = [
        base_dir.parent / "assets" / "icons" / "device_pscamera.png",
        base_dir.parent / "assets" / "icons" / "IconePSCAMERA.png",
        base_dir / "assets" / "icons" / "device_pscamera.png",
    ]
    png_path = next((p for p in png_candidates if p.exists()), base_dir.parent / "assets" / "icons" / "device_pscamera.png")

    inact_rgb = (124, 179, 255) if dark_mode else (0, 67, 156)
    inact_hex = "#7CB3FF" if dark_mode else "#00439C"
    cutout_rgba = (23, 27, 36, 255) if dark_mode else (221, 240, 247, 255)

    # 1. PS4 Camera Icon (from file or vector fallback)
    ps_file_act = load_pscam_file_icon(png_path, target_box=target_box, color=(255, 255, 255), scale=scale)
    ps_file_inact = load_pscam_file_icon(png_path, target_box=target_box, color=inact_rgb, scale=scale)

    w, h = target_box[0] * scale, target_box[1] * scale

    if ps_file_act is None or ps_file_inact is None:
        img_ps_act = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img_ps_act)
        d.rounded_rectangle([int(w * 0.08), int(h * 0.28), int(w * 0.92), int(h * 0.54)],
                            radius=int(5 * scale), fill=(255, 255, 255, 255))
        lr = int(3.8 * scale)
        cy = int(h * 0.41)
        d.ellipse([int(w * 0.30) - lr, cy - lr, int(w * 0.30) + lr, cy + lr], fill=(0, 67, 156, 255))
        d.ellipse([int(w * 0.70) - lr, cy - lr, int(w * 0.70) + lr, cy + lr], fill=(0, 67, 156, 255))
        d.rectangle([int(w * 0.44), int(h * 0.54), int(w * 0.56), int(h * 0.76)], fill=(255, 255, 255, 255))
        d.rounded_rectangle([int(w * 0.25), int(h * 0.76), int(w * 0.75), int(h * 0.86)],
                            radius=int(2 * scale), fill=(255, 255, 255, 255))
        ps_file_act = img_ps_act if scale > 1 else img_ps_act.resize(target_box, Image.Resampling.LANCZOS)

        img_ps_inact = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img_ps_inact)
        d.rounded_rectangle([int(w * 0.08), int(h * 0.28), int(w * 0.92), int(h * 0.54)],
                            radius=int(5 * scale), fill=(*inact_rgb, 255))
        d.ellipse([int(w * 0.30) - lr, cy - lr, int(w * 0.30) + lr, cy + lr], fill=cutout_rgba)
        d.ellipse([int(w * 0.70) - lr, cy - lr, int(w * 0.70) + lr, cy + lr], fill=cutout_rgba)
        d.rectangle([int(w * 0.44), int(h * 0.54), int(w * 0.56), int(h * 0.76)], fill=(*inact_rgb, 255))
        d.rounded_rectangle([int(w * 0.25), int(h * 0.76), int(w * 0.75), int(h * 0.86)],
                            radius=int(2 * scale), fill=(*inact_rgb, 255))
        ps_file_inact = img_ps_inact if scale > 1 else img_ps_inact.resize(target_box, Image.Resampling.LANCZOS)

    # 2. Webcam Icon from device_webcam.svg (with vector fallback)
    webcam_svg_candidates = [
        base_dir.parent / "assets" / "icons" / "device_webcam.svg",
        base_dir.parent / "assets" / "icons" / "webcam.svg",
        base_dir / "assets" / "icons" / "device_webcam.svg",
    ]
    webcam_svg_path = next((p for p in webcam_svg_candidates if p.exists()), None)

    web_act_pil = render_svg_icon_pil(webcam_svg_path, size=target_box, color_hex="#FFFFFF", scale=scale) if webcam_svg_path else None
    web_inact_pil = render_svg_icon_pil(webcam_svg_path, size=target_box, color_hex=inact_hex, scale=scale) if webcam_svg_path else None

    if web_act_pil is None or web_inact_pil is None:
        cr = int(7 * scale)
        ccx = w // 2
        ccy = int(h * 0.38)
        stem_top = ccy + cr - int(1 * scale)
        stem_bottom = int(h * 0.80)

        # 2.1 Active Webcam Icon (White on PlayStation Blue)
        img_web_act = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img_web_act)
        d.ellipse([ccx - cr, ccy - cr, ccx + cr, ccy + cr], fill=(255, 255, 255, 255))
        d.ellipse([ccx - int(5 * scale), ccy - int(5 * scale), ccx + int(5 * scale), ccy + int(5 * scale)],
                  fill=(221, 240, 247, 255))
        d.ellipse([ccx - int(3 * scale), ccy - int(3 * scale), ccx + int(3 * scale), ccy + int(3 * scale)],
                  fill=(0, 67, 156, 255))
        d.ellipse([ccx - int(2 * scale), ccy - int(2 * scale), ccx - int(0.5 * scale), ccy - int(0.5 * scale)],
                  fill=(255, 255, 255, 255))
        d.rectangle([int(w * 0.45), stem_top, int(w * 0.55), stem_bottom], fill=(255, 255, 255, 255))
        d.rounded_rectangle([int(w * 0.24), stem_bottom, int(w * 0.76), int(h * 0.92)],
                            radius=int(2 * scale), fill=(255, 255, 255, 255))
        web_act_pil = img_web_act if scale > 1 else img_web_act.resize(target_box, Image.Resampling.LANCZOS)

        # 2.2 Inactive Webcam Icon
        img_web_inact = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img_web_inact)
        d.ellipse([ccx - cr, ccy - cr, ccx + cr, ccy + cr], fill=(*inact_rgb, 255))
        d.ellipse([ccx - int(5 * scale), ccy - int(5 * scale), ccx + int(5 * scale), ccy + int(5 * scale)],
                  fill=cutout_rgba)
        d.ellipse([ccx - int(3 * scale), ccy - int(3 * scale), ccx + int(3 * scale), ccy + int(3 * scale)],
                  fill=(*inact_rgb, 255))
        d.ellipse([ccx - int(2 * scale), ccy - int(2 * scale), ccx - int(0.5 * scale), ccy - int(0.5 * scale)],
                  fill=(255, 255, 255, 255))
        d.rectangle([int(w * 0.45), stem_top, int(w * 0.55), stem_bottom], fill=(*inact_rgb, 255))
        d.rounded_rectangle([int(w * 0.24), stem_bottom, int(w * 0.76), int(h * 0.92)],
                            radius=int(2 * scale), fill=(*inact_rgb, 255))
        web_inact_pil = img_web_inact if scale > 1 else img_web_inact.resize(target_box, Image.Resampling.LANCZOS)

    return ps_file_act, ps_file_inact, web_act_pil, web_inact_pil


def generate_icons(target_box=(38, 26), scale: int = 4, dark_mode: bool = False):
    """Alias for generate_icons_pil returning supersampled PIL.Image icons."""
    return generate_icons_pil(target_box=target_box, scale=scale, dark_mode=dark_mode)


def render_svg_icon_pil(svg_path: Path, size: tuple = (18, 18), color_hex: str = "#0F172A", scale: int = 4):
    """
    Renders an SVG file to a transparent, tinted PIL RGBA Image.
    Uses Qt's QSvgRenderer with Antialiasing and SmoothPixmapTransform.
    Returns (w*scale, h*scale) supersampled image for crisp Retina/High-DPI rendering.
    """
    if not svg_path or not Path(svg_path).exists():
        return None
    try:
        from PySide6.QtGui import QImage, QPainter, QColor
        from PySide6.QtCore import Qt
        from PySide6.QtSvg import QSvgRenderer
        from PySide6.QtWidgets import QApplication

        if QApplication.instance() is None:
            import os
            # Never hijack QT_QPA_PLATFORM=offscreen for the entire process if called before GUI boot;
            # only bootstrap an offscreen QApplication when the environment explicitly requested it.
            if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
                QApplication([])
            else:
                return None

        ren = QSvgRenderer(str(svg_path))
        if not ren.isValid():
            return None

        w, h = size
        pw, ph = w * scale, h * scale
        qimg = QImage(pw, ph, QImage.Format.Format_RGBA8888)
        qimg.fill(Qt.GlobalColor.transparent)
        p = QPainter(qimg)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        from PySide6.QtCore import QRectF
        d_size = ren.defaultSize()
        if d_size.isValid() and d_size.width() > 0 and d_size.height() > 0:
            scale_fit = min(pw / d_size.width(), ph / d_size.height()) * 0.85
            draw_w = d_size.width() * scale_fit
            draw_h = d_size.height() * scale_fit
            draw_x = (pw - draw_w) / 2.0
            draw_y = (ph - draw_h) / 2.0
            ren.render(p, QRectF(draw_x, draw_y, draw_w, draw_h))
        else:
            ren.render(p)

        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        p.fillRect(qimg.rect(), QColor(color_hex))
        p.end()

        pil_raw = Image.frombytes("RGBA", (pw, ph), qimg.bits().tobytes())
        return pil_raw
    except Exception:
        return None


def generate_tab_icons_pil(size=(18, 18), scale: int = 4, dark_mode: bool = False):
    """
    Renders supersampled PIL.Image RGBA icons for the top navigation tabs & sidebar controls:
    1. Settings SVG icon for 'Video Settings' (active & inactive)
    2. Tracking SVG icon for 'Tracking' (active, inactive, & disabled)
    3. Lab SVG icon for 'Experimental' (active & inactive)
    Returns (settings_act, settings_inact, sliders_act, sliders_inact, sliders_disabled, lab_act, lab_inact).
    """
    base_dir = Path(__file__).resolve().parent
    settings_candidates = [
        base_dir.parent / "assets" / "icons" / "tab_settings.svg",
        base_dir.parent / "assets" / "icons" / "settings.svg",
        base_dir / "assets" / "icons" / "tab_settings.svg",
    ]
    settings_path = next((p for p in settings_candidates if p.exists()), None)

    tracking_candidates = [
        base_dir.parent / "assets" / "icons" / "tab_tracking.svg",
        base_dir.parent / "assets" / "icons" / "trackingicon.svg",
        base_dir / "assets" / "icons" / "tab_tracking.svg",
    ]
    tracking_path = next((p for p in tracking_candidates if p.exists()), None)

    lab_candidates = [
        base_dir.parent / "assets" / "icons" / "tab_experimental.svg",
        base_dir.parent / "assets" / "icons" / "lab.svg",
        base_dir / "assets" / "icons" / "tab_experimental.svg",
    ]
    lab_path = next((p for p in lab_candidates if p.exists()), None)

    col_act = "#F2F4F8" if dark_mode else "#0F172A"
    col_inact = "#9BA3B4" if dark_mode else "#64748B"
    col_disabled = "#565F72" if dark_mode else "#94A3B8"

    set_act = render_svg_icon_pil(settings_path, size=size, color_hex=col_act, scale=scale)
    set_inact = render_svg_icon_pil(settings_path, size=size, color_hex=col_inact, scale=scale)
    slid_act = render_svg_icon_pil(tracking_path, size=size, color_hex=col_act, scale=scale)
    slid_inact = render_svg_icon_pil(tracking_path, size=size, color_hex=col_inact, scale=scale)
    slid_dis = render_svg_icon_pil(tracking_path, size=size, color_hex=col_disabled, scale=scale)
    lab_act = render_svg_icon_pil(lab_path, size=size, color_hex=col_act, scale=scale)
    lab_inact = render_svg_icon_pil(lab_path, size=size, color_hex=col_inact, scale=scale)

    # Procedural vector fallbacks if SVGs cannot be loaded/rendered
    if (
        set_act is None
        or set_inact is None
        or slid_act is None
        or slid_inact is None
        or slid_dis is None
        or lab_act is None
        or lab_inact is None
    ):
        w, h = size[0] * scale, size[1] * scale

        def make_gear(color):
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            cx, cy = w / 2, h / 2
            r_outer = w * 0.44
            r_inner = w * 0.30
            r_hole = w * 0.15
            teeth = 8
            for i in range(teeth):
                angle = (2 * math.pi / teeth) * i
                tw = 0.22
                pts = [
                    (cx + r_inner * math.cos(angle - tw), cy + r_inner * math.sin(angle - tw)),
                    (cx + r_outer * math.cos(angle - tw * 0.65), cy + r_outer * math.sin(angle - tw * 0.65)),
                    (cx + r_outer * math.cos(angle + tw * 0.65), cy + r_outer * math.sin(angle + tw * 0.65)),
                    (cx + r_inner * math.cos(angle + tw), cy + r_inner * math.sin(angle + tw)),
                ]
                d.polygon(pts, fill=color)
            d.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], fill=color)
            d.ellipse([cx - r_hole, cy - r_hole, cx + r_hole, cy + r_hole], fill=(0, 0, 0, 0))
            return img

        def make_tracking_target(color):
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            lw = max(2, int(1.8 * scale))
            # 4 Corners for tracking viewfinder target
            m = int(2.5 * scale)
            corner_len = int(4.5 * scale)
            # Top-left
            d.line([(m, m), (m + corner_len, m)], fill=color, width=lw)
            d.line([(m, m), (m, m + corner_len)], fill=color, width=lw)
            # Top-right
            d.line([(w - m, m), (w - m - corner_len, m)], fill=color, width=lw)
            d.line([(w - m, m), (w - m, m + corner_len)], fill=color, width=lw)
            # Bottom-left
            d.line([(m, h - m), (m + corner_len, h - m)], fill=color, width=lw)
            d.line([(m, h - m), (m, h - m - corner_len)], fill=color, width=lw)
            # Bottom-right
            d.line([(w - m, h - m), (w - m - corner_len, h - m)], fill=color, width=lw)
            d.line([(w - m, h - m), (w - m, h - m - corner_len)], fill=color, width=lw)
            # Center crosshair
            cx, cy = w // 2, h // 2
            ch_len = int(3.5 * scale)
            d.line([(cx - ch_len, cy), (cx + ch_len, cy)], fill=color, width=lw)
            d.line([(cx, cy - ch_len), (cx, cy + ch_len)], fill=color, width=lw)
            return img

        def make_lab(color):
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            cx = w // 2
            top_y = int(h * 0.12)
            neck_bottom = int(h * 0.42)
            neck_w = int(w * 0.20)
            rim_w = int(w * 0.32)
            bot_y = int(h * 0.88)
            bot_w = int(w * 0.72)
            d.rounded_rectangle(
                [cx - rim_w // 2, top_y - int(1.5 * scale), cx + rim_w // 2, top_y + int(1.5 * scale)],
                radius=int(1 * scale), fill=color
            )
            d.rectangle([cx - neck_w // 2, top_y, cx + neck_w // 2, neck_bottom], fill=color)
            pts = [
                (cx - neck_w // 2, neck_bottom),
                (cx + neck_w // 2, neck_bottom),
                (cx + bot_w // 2, bot_y),
                (cx - bot_w // 2, bot_y),
            ]
            d.polygon(pts, fill=color)
            return img

        col_act_tuple = (242, 244, 248, 255) if dark_mode else (15, 23, 42, 255)
        col_inact_tuple = (155, 163, 180, 255) if dark_mode else (100, 116, 139, 255)
        col_dis_tuple = (86, 95, 114, 255) if dark_mode else (148, 163, 184, 255)
        if set_act is None:
            set_act = make_gear(col_act_tuple)
        if set_inact is None:
            set_inact = make_gear(col_inact_tuple)
        if slid_act is None:
            slid_act = make_tracking_target(col_act_tuple)
        if slid_inact is None:
            slid_inact = make_tracking_target(col_inact_tuple)
        if slid_dis is None:
            slid_dis = make_tracking_target(col_dis_tuple)
        if lab_act is None:
            lab_act = make_lab(col_act_tuple)
        if lab_inact is None:
            lab_inact = make_lab(col_inact_tuple)

    return set_act, set_inact, slid_act, slid_inact, slid_dis, lab_act, lab_inact


def generate_tab_icons(size=(18, 18), scale: int = 4, dark_mode: bool = False):
    """Alias for generate_tab_icons_pil returning supersampled PIL.Image tab icons."""
    return generate_tab_icons_pil(size=size, scale=scale, dark_mode=dark_mode)


def generate_mode_icons_pil(size=(15, 15), scale: int = 4, dark_mode: bool = False):
    """
    Renders supersampled PIL.Image RGBA icons strictly from SVG assets present in `assets/icons/`:
    - performance (and legacy 'competitive' alias): mode_competitive.svg
    - balanced: mode_balanced.svg
    - high: mode_high.svg (returns (None, None) when absent — no invented fallback)
    - custom: mode_custom.svg (returns (None, None) when absent — no invented fallback)
    Returns dict: {pid: (pil_act_or_None, pil_inact_or_None)} rendered at size * scale.
    """
    base_dir = Path(__file__).resolve().parent

    def find_icon(name_candidates):
        for name in name_candidates:
            for parent in [base_dir.parent / "assets" / "icons", base_dir.parent / "assets", base_dir / "assets" / "icons", base_dir / "assets"]:
                p = parent / name
                if p.exists():
                    return p
        return None

    col_act = "#5EA0FF" if dark_mode else "#00439C"
    col_inact = "#9BA3B4" if dark_mode else "#64748B"

    def load_pair(name_candidates):
        svg_path = find_icon(name_candidates)
        if svg_path is None:
            return None, None
        return (
            render_svg_icon_pil(svg_path, size=size, color_hex=col_act, scale=scale),
            render_svg_icon_pil(svg_path, size=size, color_hex=col_inact, scale=scale),
        )

    perf_pair = load_pair(["mode_performance.svg", "mode_competitive.svg"])
    bal_pair = load_pair(["mode_balanced.svg"])
    high_pair = load_pair(["mode_high.svg"])
    custom_pair = load_pair(["mode_custom.svg"])

    return {
        "performance": perf_pair,
        "balanced": bal_pair,
        "high": high_pair,
        "custom": custom_pair,
        "competitive": perf_pair,
    }


def generate_mode_icons(size=(15, 15), scale: int = 4, dark_mode: bool = False):
    """Alias for generate_mode_icons_pil returning {pid: (pil_act, pil_inact)}."""
    return generate_mode_icons_pil(size=size, scale=scale, dark_mode=dark_mode)


def generate_status_icons_pil(size=(38, 38), scale: int = 4, dark_mode: bool = False):
    """
    Renders supersampled PIL.Image RGBA status badges for device connection status:
    1. Error: Red circular badge with a large, crisp X.
    2. OK: Green circular badge with a crisp checkmark.
    3. Warn: Amber circular badge with an exclamation mark.
    Returns (pil_err, pil_ok, pil_warn) rendered at size * scale.
    """
    w, h = size[0] * scale, size[1] * scale
    pad = int(1.5 * scale)
    cx, cy = w / 2, h / 2

    if dark_mode:
        err_fill, err_out, err_fg = (58, 23, 29, 255), (127, 45, 56, 255), (248, 113, 113, 255)
        ok_fill, ok_out, ok_fg = (19, 46, 33, 255), (36, 94, 65, 255), (74, 222, 128, 255)
        warn_fill, warn_out, warn_fg = (56, 40, 16, 255), (112, 80, 28, 255), (251, 191, 36, 255)
    else:
        err_fill, err_out, err_fg = (254, 226, 226, 255), (252, 165, 165, 255), (220, 38, 38, 255)
        ok_fill, ok_out, ok_fg = (209, 250, 229, 255), (134, 239, 172, 255), (5, 150, 105, 255)
        warn_fill, warn_out, warn_fg = (254, 243, 199, 255), (252, 211, 77, 255), (217, 119, 6, 255)

    # 1. Error (Large X badge)
    img_err = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d_err = ImageDraw.Draw(img_err)
    d_err.ellipse([pad, pad, w - pad, h - pad], fill=err_fill, outline=err_out, width=int(1.2 * scale))
    r = int(7.5 * scale)
    lw = int(3.2 * scale)
    d_err.line([(cx - r, cy - r), (cx + r, cy + r)], fill=err_fg, width=lw)
    d_err.line([(cx - r, cy + r), (cx + r, cy - r)], fill=err_fg, width=lw)
    cr = lw / 2.0
    for px, py in [(cx - r, cy - r), (cx + r, cy + r), (cx - r, cy + r), (cx + r, cy - r)]:
        d_err.ellipse([px - cr, py - cr, px + cr, py + cr], fill=err_fg)
    pil_err = img_err if scale > 1 else img_err.resize(size, Image.Resampling.LANCZOS)

    # 2. OK (Checkmark badge)
    img_ok = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d_ok = ImageDraw.Draw(img_ok)
    d_ok.ellipse([pad, pad, w - pad, h - pad], fill=ok_fill, outline=ok_out, width=int(1.2 * scale))
    lw = int(3.2 * scale)
    pts = [
        (cx - int(7 * scale), cy + int(0.5 * scale)),
        (cx - int(2 * scale), cy + int(5.5 * scale)),
        (cx + int(7.5 * scale), cy - int(4.5 * scale))
    ]
    d_ok.line(pts, fill=ok_fg, width=lw, joint="curve")
    cr = lw / 2.0
    d_ok.ellipse([pts[0][0] - cr, pts[0][1] - cr, pts[0][0] + cr, pts[0][1] + cr], fill=ok_fg)
    d_ok.ellipse([pts[2][0] - cr, pts[2][1] - cr, pts[2][0] + cr, pts[2][1] + cr], fill=ok_fg)
    pil_ok = img_ok if scale > 1 else img_ok.resize(size, Image.Resampling.LANCZOS)

    # 3. Warn (! badge)
    img_warn = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d_warn = ImageDraw.Draw(img_warn)
    d_warn.ellipse([pad, pad, w - pad, h - pad], fill=warn_fill, outline=warn_out, width=int(1.2 * scale))
    lw = int(3.2 * scale)
    d_warn.line([(cx, cy - int(7 * scale)), (cx, cy + int(1.5 * scale))], fill=warn_fg, width=lw)
    cr = lw / 2.0
    d_warn.ellipse([cx - cr, cy - int(7 * scale) - cr, cx + cr, cy - int(7 * scale) + cr], fill=warn_fg)
    d_warn.ellipse([cx - cr, cy + int(1.5 * scale) - cr, cx + cr, cy + int(1.5 * scale) + cr], fill=warn_fg)
    d_warn.ellipse([cx - cr, cy + int(4.5 * scale) - cr, cx + cr, cy + int(4.5 * scale) + cr], fill=warn_fg)
    pil_warn = img_warn if scale > 1 else img_warn.resize(size, Image.Resampling.LANCZOS)

    return pil_err, pil_ok, pil_warn


def generate_phone_ctrl_icons_pil(target_box=(38, 26), scale: int = 4, dark_mode: bool = False):
    """
    Renders supersampled PIL.Image RGBA icons for the 'Phone Controller' sidebar navigation card
    using assets/icons/device_phone_controller.svg (mobile-hand.svg).
    """
    base_dir = Path(__file__).resolve().parent
    ctrl_svg_candidates = [
        base_dir.parent / "assets" / "icons" / "device_phone_controller.svg",
        base_dir / "assets" / "icons" / "device_phone_controller.svg",
    ]
    ctrl_svg_path = next((p for p in ctrl_svg_candidates if p.exists()), None)
    inact_hex = "#7CB3FF" if dark_mode else "#00439C"

    act = render_svg_icon_pil(ctrl_svg_path, size=target_box, color_hex="#FFFFFF", scale=scale) if ctrl_svg_path else None
    inact = render_svg_icon_pil(ctrl_svg_path, size=target_box, color_hex=inact_hex, scale=scale) if ctrl_svg_path else None
    if act is not None and inact is not None:
        return act, inact
    return generate_phone_cam_icons_pil(target_box=target_box, scale=scale, dark_mode=dark_mode)


def generate_phone_cam_icons_pil(target_box=(38, 26), scale: int = 4, dark_mode: bool = False):
    """
    Renders supersampled PIL.Image RGBA icons for the 'Phone Camera' sidebar navigation card.
    Loads assets/icons/phone.svg using render_svg_icon_pil with crisp supersampling,
    falling back to procedural vector smartphone silhouette if the SVG cannot be rendered.
    Returns (pil_phone_act, pil_phone_inact) rendered at target_box * scale.
    """
    base_dir = Path(__file__).resolve().parent
    phone_svg_candidates = [
        base_dir.parent / "assets" / "icons" / "device_phone.svg",
        base_dir.parent / "assets" / "icons" / "phone.svg",
        base_dir / "assets" / "icons" / "device_phone.svg",
    ]
    phone_svg_path = next((p for p in phone_svg_candidates if p.exists()), None)

    inact_hex = "#7CB3FF" if dark_mode else "#00439C"
    inact_rgb = (124, 179, 255, 255) if dark_mode else (0, 67, 156, 255)
    cutout_rgba = (23, 27, 36, 255) if dark_mode else (221, 240, 247, 255)

    phone_act = render_svg_icon_pil(phone_svg_path, size=target_box, color_hex="#FFFFFF", scale=scale) if phone_svg_path else None
    phone_inact = render_svg_icon_pil(phone_svg_path, size=target_box, color_hex=inact_hex, scale=scale) if phone_svg_path else None

    if phone_act is None or phone_inact is None:
        w, h = target_box[0] * scale, target_box[1] * scale

        def make_phone_icon(fg_col, cutout_col):
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            # Smartphone vertical body
            px0, py0 = int(w * 0.24), int(h * 0.06)
            px1, py1 = int(w * 0.64), int(h * 0.94)
            d.rounded_rectangle([px0, py0, px1, py1], radius=int(3.2 * scale), fill=fg_col)

            # Screen / camera lens aperture
            cx = (px0 + px1) // 2
            cy = int(h * 0.46)
            r_outer = int(4.2 * scale)
            r_inner = int(2.0 * scale)
            d.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], fill=cutout_col)
            d.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], fill=fg_col)

            # Bottom home bar indicator
            hb_w = int(3.5 * scale)
            hb_y = int(h * 0.82)
            d.line([(cx - hb_w, hb_y), (cx + hb_w, hb_y)], fill=cutout_col, width=max(1, int(1.3 * scale)))

            # Wireless signal arcs on the right side of the phone
            wx = int(w * 0.66)
            wy = int(h * 0.50)
            lw = max(1, int(1.6 * scale))
            for r_arc in (int(4.5 * scale), int(8.0 * scale)):
                bbox = [wx - r_arc, wy - r_arc, wx + r_arc, wy + r_arc]
                d.arc(bbox, start=-42, end=42, fill=fg_col, width=lw)
            return img

        if phone_act is None:
            phone_act = make_phone_icon((255, 255, 255, 255), (0, 67, 156, 255))
        if phone_inact is None:
            phone_inact = make_phone_icon(inact_rgb, cutout_rgba)

    return phone_act, phone_inact


def generate_reload_icon_pil(size=(15, 15), scale: int = 4, dark_mode: bool = False):
    """
    Renders supersampled PIL.Image RGBA icons for reload/refresh buttons across the UI.
    Loads assets/icons/reload.svg tinted in PlayStation Blue (active) and Muted Slate (disabled),
    with a crisp vector arc fallback if the SVG cannot be rendered.
    Returns (pil_reload_act, pil_reload_disabled) rendered at size * scale.
    """
    base_dir = Path(__file__).resolve().parent
    svg_candidates = [
        base_dir.parent / "assets" / "icons" / "ui_reload.svg",
        base_dir.parent / "assets" / "icons" / "reload.svg",
        base_dir / "assets" / "icons" / "ui_reload.svg",
    ]
    svg_path = next((p for p in svg_candidates if p.exists()), None)

    act_hex = "#7CB3FF" if dark_mode else "#00439C"
    dis_hex = "#565F72" if dark_mode else "#94A3B8"
    reload_act = render_svg_icon_pil(svg_path, size=size, color_hex=act_hex, scale=scale) if svg_path else None
    reload_dis = render_svg_icon_pil(svg_path, size=size, color_hex=dis_hex, scale=scale) if svg_path else None

    if reload_act is None or reload_dis is None:
        w, h = size[0] * scale, size[1] * scale

        def make_reload(col):
            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            pad = int(w * 0.16)
            lw = max(2, int(2.0 * scale))
            d.arc([pad, pad, w - pad, h - pad], start=35, end=330, fill=col, width=lw)
            return img

        if reload_act is None:
            reload_act = make_reload((124, 179, 255, 255) if dark_mode else (0, 67, 156, 255))
        if reload_dis is None:
            reload_dis = make_reload((86, 95, 114, 255) if dark_mode else (148, 163, 184, 255))

    return reload_act, reload_dis


def tint_rgba_image_pil(img_path: Path, color_rgb=(242, 244, 248)):
    """Loads an RGBA PNG icon and tints its non-transparent pixels to `color_rgb`, preserving alpha."""
    if not img_path or not Path(img_path).is_file():
        return None
    try:
        import numpy as np
        im = Image.open(img_path).convert("RGBA")
        arr = np.array(im)
        out = np.zeros_like(arr)
        out[:, :, 0] = color_rgb[0]
        out[:, :, 1] = color_rgb[1]
        out[:, :, 2] = color_rgb[2]
        out[:, :, 3] = arr[:, :, 3]
        return Image.fromarray(out, "RGBA")
    except Exception:
        return None


def get_dropdown_arrow_url(arrow_path: Path, dark_mode: bool = False) -> str:
    """
    Returns a forward-slash file URL string for the combobox dropdown chevron.
    In Dark Mode, creates/reuses a content-hashed light-tinted PNG in the system temp directory
    so chevrons stay crisp and automatically invalidate when the source asset changes.
    """
    if not dark_mode or not arrow_path or not Path(arrow_path).is_file():
        return str(arrow_path).replace("\\", "/")
    try:
        import hashlib
        import tempfile
        src_path = Path(arrow_path)
        digest = hashlib.sha256(src_path.read_bytes()).hexdigest()[:8]
        out_path = Path(tempfile.gettempdir()) / f"legacy_pscam_ui_arrow_down_dark_{digest}.png"
        if not out_path.exists():
            tinted = tint_rgba_image_pil(src_path, color_rgb=(176, 186, 206))
            if tinted is not None:
                tinted.save(out_path, format="PNG")
        if out_path.exists():
            return str(out_path).replace("\\", "/")
    except Exception:
        pass
    return str(arrow_path).replace("\\", "/")


def generate_kofi_icon_pil(size=(18, 15), scale: int = 4, dark_mode: bool = False):
    """
    Renders a crisp, anti-aliased Ko-fi coffee cup icon with its signature coral heart (#FF5E5B).
    Uses Qt's QSvgRenderer with 4x supersampling for Retina/High-DPI clarity, with a Pillow fallback.
    """
    w, h = size
    pw, ph = w * scale, h * scale
    stroke = "#E2E8F0" if dark_mode else "#334155"
    cup_fill = "#FFFFFF"
    heart_fill = "#FF5E5B"
    svg_bytes = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 20">'
        f'<path d="M2.2 3.2h14.6a1.1 1.1 0 0 1 1.1 1.1v1.4h1.4a3.7 3.7 0 0 1 0 7.4h-1.6'
        f'c-.5 2.4-2.5 4.2-5 4.2H7.2a5.1 5.1 0 0 1-5-5.1V4.3a1.1 1.1 0 0 1 1.1-1.1z'
        f'M17.9 7.5v3.8h1.3a1.9 1.9 0 0 0 0-3.8h-1.3z"'
        f' fill="{cup_fill}" stroke="{stroke}" stroke-width="1.35" stroke-linejoin="round"/>'
        f'<path d="M10.0 14.3c-.2 0-.4-.1-.6-.2-1.7-1.2-3.4-2.6-3.4-4.2 0-1.3 1.0-2.2 2.2-2.2'
        f' 0.8 0 1.4.4 1.8 1.0.4-.6 1.0-1.0 1.8-1.0 1.2 0 2.2.9 2.2 2.2 0 1.6-1.7 3.0-3.4 4.2'
        f'-.2.1-.4.2-.6.2z" fill="{heart_fill}"/>'
        "</svg>"
    ).encode("utf-8")

    try:
        from PySide6.QtCore import QByteArray, Qt
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer
        from PySide6.QtWidgets import QApplication

        if QApplication.instance() is not None:
            ren = QSvgRenderer(QByteArray(svg_bytes))
            if ren.isValid():
                qimg = QImage(pw, ph, QImage.Format.Format_RGBA8888)
                qimg.fill(Qt.GlobalColor.transparent)
                painter = QPainter(qimg)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                ren.render(painter)
                painter.end()
                raw = qimg.constBits().tobytes()
                return Image.frombytes("RGBA", (pw, ph), raw, "raw", "RGBA")
    except Exception:
        pass

    # Pure Pillow vector fallback (4x supersampled)
    img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s_col = (226, 232, 240, 255) if dark_mode else (51, 65, 85, 255)
    lw = max(1, int(scale * 1.2))
    # Handle ring on the right
    d.ellipse(
        [int(pw * 0.62), int(ph * 0.28), int(pw * 0.94), int(ph * 0.72)],
        outline=s_col,
        width=lw,
    )
    # Cup body
    d.rounded_rectangle(
        [int(pw * 0.08), int(ph * 0.14), int(pw * 0.74), int(ph * 0.88)],
        radius=int(ph * 0.24),
        fill=(255, 255, 255, 255),
        outline=s_col,
        width=lw,
    )
    # Coral heart inside cup
    cx, cy = int(pw * 0.41), int(ph * 0.54)
    r = max(2, int(ph * 0.12))
    d.ellipse([cx - int(r * 1.8), cy - r, cx, cy + r], fill=(255, 94, 91, 255))
    d.ellipse([cx, cy - r, cx + int(r * 1.8), cy + r], fill=(255, 94, 91, 255))
    d.polygon(
        [(cx - int(r * 1.75), cy + int(r * 0.2)), (cx + int(r * 1.75), cy + int(r * 0.2)), (cx, cy + int(r * 2.1))],
        fill=(255, 94, 91, 255),
    )
    return img


def generate_status_icons(size=(38, 38), scale: int = 4, dark_mode: bool = False):
    """Alias for generate_status_icons_pil returning supersampled PIL.Image status badges."""
    return generate_status_icons_pil(size=size, scale=scale, dark_mode=dark_mode)


def _render_svg_to_pil(svg_str: str, pw: int, ph: int):
    """Renders an inline SVG string via Qt QSvgRenderer into an RGBA Pillow Image when QApplication is active."""
    try:
        from PySide6.QtCore import QByteArray, Qt
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer
        from PySide6.QtWidgets import QApplication

        if QApplication.instance() is not None:
            ren = QSvgRenderer(QByteArray(svg_str.encode("utf-8")))
            if ren.isValid():
                qimg = QImage(pw, ph, QImage.Format.Format_RGBA8888)
                qimg.fill(Qt.GlobalColor.transparent)
                painter = QPainter(qimg)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                ren.render(painter)
                painter.end()
                raw = qimg.constBits().tobytes()
                return Image.frombytes("RGBA", (pw, ph), raw, "raw", "RGBA")
    except Exception:
        pass
    return None


def generate_weather_icons_pil(size=(38, 28), scale: int = 4, dark_mode: bool = False) -> dict:
    """
    Generates crisp 4x-supersampled weather icons for the sidebar weather balloon:
    `sun`, `sun_cloud`, `cloud`, `wind`, and `rain`.
    Uses QSvgRenderer with pure Pillow fallback for crisp rendering in Light & Dark Mode.
    """
    w, h = size
    pw, ph = w * scale, h * scale

    sun_fill = "#FBBF24" if dark_mode else "#F59E0B"
    sun_ray = "#FCD34D" if dark_mode else "#F59E0B"
    cloud_fill = "#E2E8F0" if dark_mode else "#F1F5F9"
    cloud_back = "#94A3B8" if dark_mode else "#CBD5E1"
    cloud_stroke = "#94A3B8" if dark_mode else "#64748B"
    wind_stroke = "#38BDF8" if dark_mode else "#0284C7"
    rain_fill = "#60A5FA" if dark_mode else "#0052B4"

    svgs = {
        "sun": (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 38 28">'
            f'<g stroke="{sun_ray}" stroke-width="2.1" stroke-linecap="round">'
            '<line x1="19" y1="2.8" x2="19" y2="5.6"/>'
            '<line x1="19" y1="22.4" x2="19" y2="25.2"/>'
            '<line x1="7.8" y1="14" x2="10.6" y2="14"/>'
            '<line x1="27.4" y1="14" x2="30.2" y2="14"/>'
            '<line x1="11.1" y1="6.1" x2="13.1" y2="8.1"/>'
            '<line x1="24.9" y1="19.9" x2="26.9" y2="21.9"/>'
            '<line x1="26.9" y1="6.1" x2="24.9" y2="8.1"/>'
            '<line x1="13.1" y1="19.9" x2="11.1" y2="21.9"/>'
            '</g>'
            f'<circle cx="19" cy="14" r="5.8" fill="{sun_fill}"/>'
            '</svg>'
        ),
        "sun_cloud": (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 38 28">'
            f'<g stroke="{sun_ray}" stroke-width="1.8" stroke-linecap="round">'
            '<line x1="24.5" y1="2.4" x2="24.5" y2="4.6"/>'
            '<line x1="31.5" y1="10.2" x2="33.7" y2="10.2"/>'
            '<line x1="29.5" y1="4.8" x2="31.1" y2="3.2"/>'
            '<line x1="19.5" y1="4.8" x2="17.9" y2="3.2"/>'
            '<line x1="29.9" y1="15.1" x2="31.4" y2="16.6"/>'
            '</g>'
            f'<circle cx="24.5" cy="10.2" r="4.6" fill="{sun_fill}"/>'
            f'<path d="M11.2 23.2h14.4a4.5 4.5 0 0 0 .5-8.97A6.1 6.1 0 0 0 14.3 12.6'
            f'a4.8 4.8 0 0 0-3.1 10.6z" fill="{cloud_fill}" stroke="{cloud_stroke}"'
            ' stroke-width="1.4" stroke-linejoin="round"/>'
            '</svg>'
        ),
        "cloud": (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 38 28">'
            f'<path d="M18.2 17.5h11.0a3.6 3.6 0 0 0 .3-7.18A4.9 4.9 0 0 0 20.1 8.8'
            f'a3.9 3.9 0 0 0-1.9 8.7z" fill="{cloud_back}" opacity="0.85"/>'
            f'<path d="M10.4 23.0h15.6a4.7 4.7 0 0 0 .5-9.37A6.4 6.4 0 0 0 14.0 11.9'
            f'a5.0 5.0 0 0 0-3.6 11.1z" fill="{cloud_fill}" stroke="{cloud_stroke}"'
            ' stroke-width="1.45" stroke-linejoin="round"/>'
            '</svg>'
        ),
        "wind": (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 38 28">'
            f'<g fill="none" stroke="{wind_stroke}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M6.0 10.2h16.8a2.7 2.7 0 1 0-2.5-3.7"/>'
            '<path d="M4.8 14.8h24.2a3.0 3.0 0 1 1-2.8 4.1"/>'
            '<path d="M8.5 19.6h10.8a2.3 2.3 0 1 1-2.1 3.2"/>'
            '</g>'
            '</svg>'
        ),
        "rain": (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 38 28">'
            f'<path d="M10.6 17.8h15.8a4.2 4.2 0 0 0 .4-8.38A5.8 5.8 0 0 0 15.5 7.9'
            f'a4.6 4.6 0 0 0-4.9 9.9z" fill="{cloud_fill}" stroke="{cloud_stroke}"'
            ' stroke-width="1.4" stroke-linejoin="round"/>'
            f'<g stroke="{rain_fill}" stroke-width="2.1" stroke-linecap="round">'
            '<line x1="13.8" y1="20.6" x2="12.2" y2="24.6"/>'
            '<line x1="19.5" y1="20.6" x2="17.9" y2="24.6"/>'
            '<line x1="25.2" y1="20.6" x2="23.6" y2="24.6"/>'
            '</g>'
            '</svg>'
        ),
    }

    result = {}
    for key, svg_str in svgs.items():
        rendered = _render_svg_to_pil(svg_str, pw, ph)
        if rendered is not None:
            result[key] = rendered
            continue

        # Pure Pillow fallback when QApplication is not initialized
        img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        sun_rgba = (251, 191, 36, 255) if dark_mode else (245, 158, 11, 255)
        cld_rgba = (226, 232, 240, 255) if dark_mode else (241, 245, 249, 255)
        stk_rgba = (148, 163, 184, 255) if dark_mode else (100, 116, 139, 255)
        wnd_rgba = (56, 189, 248, 255) if dark_mode else (2, 132, 199, 255)
        ran_rgba = (96, 165, 250, 255) if dark_mode else (0, 82, 180, 255)
        lw = max(1, int(scale * 1.5))

        if key == "sun":
            cx, cy, r = pw // 2, ph // 2, int(min(pw, ph) * 0.24)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=sun_rgba)
            for idx in range(8):
                ang = math.radians(idx * 45.0)
                d.line(
                    [
                        (cx + math.cos(ang) * (r * 1.35), cy + math.sin(ang) * (r * 1.35)),
                        (cx + math.cos(ang) * (r * 1.85), cy + math.sin(ang) * (r * 1.85)),
                    ],
                    fill=sun_rgba,
                    width=lw,
                )
        elif key == "sun_cloud":
            d.ellipse([int(pw * 0.50), int(ph * 0.14), int(pw * 0.78), int(ph * 0.52)], fill=sun_rgba)
            d.rounded_rectangle(
                [int(pw * 0.18), int(ph * 0.42), int(pw * 0.78), int(ph * 0.84)],
                radius=int(ph * 0.20),
                fill=cld_rgba,
                outline=stk_rgba,
                width=max(1, scale),
            )
        elif key == "cloud":
            d.rounded_rectangle(
                [int(pw * 0.18), int(ph * 0.36), int(pw * 0.82), int(ph * 0.82)],
                radius=int(ph * 0.22),
                fill=cld_rgba,
                outline=stk_rgba,
                width=max(1, scale),
            )
        elif key == "wind":
            for y_frac, x1_frac in ((0.35, 0.70), (0.54, 0.84), (0.73, 0.60)):
                y_px = int(ph * y_frac)
                d.line([(int(pw * 0.14), y_px), (int(pw * x1_frac), y_px)], fill=wnd_rgba, width=lw)
        else:  # rain
            d.rounded_rectangle(
                [int(pw * 0.18), int(ph * 0.20), int(pw * 0.82), int(ph * 0.64)],
                radius=int(ph * 0.20),
                fill=cld_rgba,
                outline=stk_rgba,
                width=max(1, scale),
            )
            for x_frac in (0.35, 0.50, 0.65):
                x0 = int(pw * x_frac)
                d.line([(x0, int(ph * 0.72)), (x0 - int(pw * 0.04), int(ph * 0.90))], fill=ran_rgba, width=lw)
        result[key] = img
    return result


def generate_shenanigans_tab_icon_pil(size=(18, 18), scale: int = 4, dark_mode: bool = False):
    """
    Renders active and inactive 4x-supersampled party popper / confetti cannon icons
    for the 'Shenanigans' Settings tab (SVG via QSvgRenderer with Pillow fallback).
    """
    w, h = size
    pw, ph = w * scale, h * scale

    act_stroke = "#F1F5F9" if dark_mode else "#1D1D1F"
    inact_stroke = "#94A3B8" if dark_mode else "#6E6E73"
    confetti_a = "#3B82F6" if dark_mode else "#0052B4"
    confetti_b = "#FBBF24" if dark_mode else "#F59E0B"
    confetti_c = "#F472B6" if dark_mode else "#EC4899"

    def _build_svg(stroke: str, colorful: bool) -> str:
        c1 = confetti_a if colorful else stroke
        c2 = confetti_b if colorful else stroke
        c3 = confetti_c if colorful else stroke
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">'
            f'<path d="M4.2 19.8 L8.4 9.2 L14.8 15.6 Z" stroke="{stroke}"'
            ' stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<line x1="7.1" y1="12.5" x2="11.5" y2="16.9" stroke="{stroke}" stroke-width="1.4" stroke-linecap="round"/>'
            f'<path d="M13.2 8.8 C14.5 6.8 16.5 5.6 18.8 5.2" stroke="{c1}" stroke-width="1.8" stroke-linecap="round"/>'
            f'<path d="M15.4 12.0 C17.4 11.4 19.2 11.5 20.8 12.4" stroke="{c3}" stroke-width="1.8" stroke-linecap="round"/>'
            f'<path d="M10.4 6.4 C10.6 4.7 11.3 3.4 12.6 2.6" stroke="{c2}" stroke-width="1.7" stroke-linecap="round"/>'
            f'<circle cx="19.6" cy="8.4" r="1.35" fill="{c2}"/>'
            f'<circle cx="15.6" cy="3.8" r="1.2" fill="{c3}"/>'
            f'<circle cx="18.2" cy="15.8" r="1.2" fill="{c1}"/>'
            '</svg>'
        )

    def _render_variant(stroke_hex: str, colorful: bool):
        rendered = _render_svg_to_pil(_build_svg(stroke_hex, colorful), pw, ph)
        if rendered is not None:
            return rendered
        img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        if dark_mode:
            s_col = (241, 245, 249, 255) if colorful else (148, 163, 184, 255)
        else:
            s_col = (29, 29, 31, 255) if colorful else (110, 110, 115, 255)
        lw = max(1, int(scale * 1.4))
        cone = [
            (int(pw * 0.18), int(ph * 0.82)),
            (int(pw * 0.36), int(ph * 0.38)),
            (int(pw * 0.62), int(ph * 0.64)),
        ]
        d.polygon(cone, outline=s_col)
        d.line([cone[0], cone[1], cone[2], cone[0]], fill=s_col, width=lw)
        pop_a = (59, 130, 246, 255) if colorful else s_col
        pop_b = (245, 158, 11, 255) if colorful else s_col
        pop_c = (236, 72, 153, 255) if colorful else s_col
        r = max(2, int(scale * 1.2))
        for cx, cy, col in (
            (int(pw * 0.78), int(ph * 0.28), pop_a),
            (int(pw * 0.56), int(ph * 0.18), pop_b),
            (int(pw * 0.82), int(ph * 0.56), pop_c),
        ):
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        return img

    return (
        _render_variant(act_stroke, True),
        _render_variant(inact_stroke, False),
    )
