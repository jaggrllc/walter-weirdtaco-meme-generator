"""media_utils.py - image/GIF/video helpers for AI Meme & Media Studio (no Streamlit code here)."""
import io
import os
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps, ImageSequence

try:
    import imageio.v2 as imageio  # video -> GIF using the bundled imageio-ffmpeg binary
    VIDEO_AVAILABLE = True
except ImportError:
    VIDEO_AVAILABLE = False

MAX_FRAMES = 150
MAX_STATIC_SIDE = 2048
MAX_ANIM_SIDE = 720
LANCZOS = Image.Resampling.LANCZOS
IMAGE_TYPES = ["png", "jpg", "jpeg", "gif", "webp"]
VIDEO_TYPES = ["mp4", "mov", "webm", "m4v"]
FILTERS = ["Grayscale", "Sepia", "Vintage", "Invert", "Blur", "Sharpen", "Posterize", "Deep Fry"]
POSITIONS = {"Top-left": (0, 0), "Top-center": (0.5, 0), "Top-right": (1, 0), "Center": (0.5, 0.5),
             "Bottom-left": (0, 1), "Bottom-center": (0.5, 1), "Bottom-right": (1, 1)}
CAPTION_COLORS = {"white": ("white", "black"), "yellow": ("#FFE600", "black"), "black": ("black", "white")}
FONT_CANDIDATES = ["Impact.ttf", "impact.ttf", "DejaVuSans-Bold.ttf",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                   "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
                   "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "arialbd.ttf"]


# ---------------- Frames ----------------
def is_animated(media_bytes):
    try:
        with Image.open(io.BytesIO(media_bytes)) as im:
            return bool(getattr(im, "is_animated", False)) and im.n_frames > 1
    except Exception:
        return False


def fit_within(img, max_side):
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), LANCZOS)
    return img


def load_frames(media_bytes):
    im = Image.open(io.BytesIO(media_bytes))
    frames, durations = [], []
    if getattr(im, "is_animated", False):
        for i, fr in enumerate(ImageSequence.Iterator(im)):
            if i >= MAX_FRAMES:
                break
            frames.append(fit_within(fr.convert("RGBA"), MAX_ANIM_SIDE))
            durations.append(int(fr.info.get("duration") or im.info.get("duration") or 100))
    else:
        im = ImageOps.exif_transpose(im)
        frames.append(fit_within(im.convert("RGBA"), MAX_STATIC_SIDE))
        durations.append(100)
    return frames, durations


def frames_to_media(frames, durations):
    buf = io.BytesIO()
    if len(frames) > 1:
        size = frames[0].size
        rgb = [(f if f.size == size else f.resize(size, LANCZOS)).convert("RGB") for f in frames]
        rgb[0].save(buf, format="GIF", save_all=True, append_images=rgb[1:],
                    duration=[max(20, int(d)) for d in durations[:len(rgb)]], loop=0, disposal=2)
    else:
        frames[0].save(buf, format="PNG")
    return buf.getvalue()


def map_frames(media_bytes, fn):
    frames, durations = load_frames(media_bytes)
    return frames_to_media([fn(f) for f in frames], durations)


def video_to_gif(raw, ext, start=0.0, seconds=5.0, fps=10, width=480):
    if not VIDEO_AVAILABLE:
        raise RuntimeError("Video support needs imageio + imageio-ffmpeg (see requirements.txt).")
    with tempfile.NamedTemporaryFile(delete=False, suffix="." + ext) as tmp:
        tmp.write(raw)
        path = tmp.name
    frames, src_fps, step = [], 30.0, 3
    try:
        reader = imageio.get_reader(path, "ffmpeg")
        src_fps = float(reader.get_meta_data().get("fps") or 30)
        step = max(1, round(src_fps / fps))
        first, last = int(start * src_fps), int((start + seconds) * src_fps)
        for i, arr in enumerate(reader):
            if i < first:
                continue
            if i >= last or len(frames) >= MAX_FRAMES:
                break
            if (i - first) % step:
                continue
            im = Image.fromarray(arr).convert("RGBA")
            if im.width > width:
                im = im.resize((width, max(1, int(im.height * width / im.width))), LANCZOS)
            frames.append(im)
        reader.close()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    if not frames:
        raise RuntimeError("No frames could be read from that clip (check the start time).")
    return frames_to_media(frames, [int(1000 * step / src_fps)] * len(frames))


def ingest_media(raw, name="", clip_start=0.0, clip_len=5.0):
    """Normalize any upload/download (image, GIF, video) into PNG or animated-GIF bytes."""
    clean = name.lower().split("?")[0]
    ext = clean.rsplit(".", 1)[-1] if "." in clean else ""
    if ext in VIDEO_TYPES:
        return video_to_gif(raw, ext, float(clip_start), float(clip_len))
    frames, durations = load_frames(raw)
    return frames_to_media(frames, durations)


def media_info(media_bytes):
    with Image.open(io.BytesIO(media_bytes)) as im:
        w, h = im.size
        n = getattr(im, "n_frames", 1)
    kind = f"Animated GIF - {n} frames" if n > 1 else "Still image"
    return f"{kind} - {w}x{h}px - {len(media_bytes) / 1024:.0f} KB"


# ---------------- Captions ----------------
def get_font(size):
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def wrap_lines(draw, text, font, max_w):
    lines, cur = [], ""
    for word in text.split():
        test = (cur + " " + word).strip()
        if cur and draw.textlength(test, font=font) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = test
    if cur:
        lines.append(cur)
    return lines


def draw_caption(img, text, where, color="white", scale=1.0):
    if not text or not text.strip():
        return img
    img = img.convert("RGBA")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    fill, stroke = CAPTION_COLORS.get(str(color).lower(), CAPTION_COLORS["white"])
    size = max(16, int(h / 10 * scale))
    while True:
        font = get_font(size)
        lines = wrap_lines(draw, text.upper(), font, w * 0.92)
        line_h = int(size * 1.15)
        widest = max(draw.textlength(l, font=font) for l in lines)
        if (line_h * len(lines) <= h * 0.38 and widest <= w * 0.96) or size <= 14:
            break
        size = int(size * 0.9)
    block_h = line_h * len(lines)
    if where == "top":
        y = int(h * 0.03)
    elif where == "bottom":
        y = h - block_h - int(h * 0.04)
    else:
        y = (h - block_h) // 2
    sw = max(2, size // 14)
    for line in lines:
        x = (w - draw.textlength(line, font=font)) / 2
        draw.text((x, y), line, font=font, fill=fill, stroke_width=sw, stroke_fill=stroke)
        y += line_h
    return img


# ---------------- Visual edits ----------------
def _split(img):
    rgba = img.convert("RGBA")
    return rgba.convert("RGB"), rgba.getchannel("A")


def _merge(rgb, alpha):
    out = rgb.convert("RGBA")
    out.putalpha(alpha)
    return out


def apply_filter(img, name):
    rgb, alpha = _split(img)
    sepia = lambda im: ImageOps.colorize(ImageOps.grayscale(im), "#2b1a0e", "#f3e2c3")
    if name == "Grayscale":
        rgb = ImageOps.grayscale(rgb).convert("RGB")
    elif name == "Sepia":
        rgb = sepia(rgb)
    elif name == "Vintage":
        rgb = ImageEnhance.Contrast(Image.blend(ImageEnhance.Color(rgb).enhance(0.6), sepia(rgb), 0.4)).enhance(0.9)
    elif name == "Invert":
        rgb = ImageOps.invert(rgb)
    elif name == "Blur":
        rgb = rgb.filter(ImageFilter.GaussianBlur(max(1, rgb.width // 250)))
    elif name == "Sharpen":
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=2, percent=160, threshold=3))
    elif name == "Posterize":
        rgb = ImageOps.posterize(rgb, 3)
    elif name == "Deep Fry":
        rgb = ImageEnhance.Color(rgb).enhance(3.0)
        rgb = ImageEnhance.Contrast(rgb).enhance(1.8)
        rgb = ImageEnhance.Sharpness(rgb).enhance(4.0)
        b = io.BytesIO()
        rgb.save(b, "JPEG", quality=12)
        rgb = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return _merge(rgb, alpha)


def adjust_img(img, brightness=1.0, contrast=1.0, saturation=1.0):
    rgb, alpha = _split(img)
    rgb = ImageEnhance.Brightness(rgb).enhance(brightness)
    rgb = ImageEnhance.Contrast(rgb).enhance(contrast)
    rgb = ImageEnhance.Color(rgb).enhance(saturation)
    return _merge(rgb, alpha)


def remove_white_bg(img, thresh=235):
    arr = np.array(img.convert("RGBA"))
    arr[(arr[..., :3] > thresh).all(-1), 3] = 0
    return Image.fromarray(arr)


def trim_transparent(img):
    box = img.getchannel("A").getbbox()
    return img.crop(box) if box else img


def overlay_sticker(media_bytes, stk_frames, stk_durs, position, size_pct):
    base, bdur = load_frames(media_bytes)
    n = min(MAX_FRAMES, max(len(base), len(stk_frames)))
    out = []
    for i in range(n):
        frame = base[i % len(base)].copy()
        s = stk_frames[i % len(stk_frames)]
        sw = max(16, int(frame.width * size_pct / 100))
        sh = max(1, int(s.height * sw / s.width))
        if sh > frame.height * 0.9:
            sh = int(frame.height * 0.9)
            sw = max(1, int(s.width * sh / s.height))
        s = s.resize((sw, sh), LANCZOS)
        m = int(min(frame.size) * 0.03)
        fx, fy = POSITIONS.get(position, (1, 1))
        x = int(m + fx * max(0, frame.width - sw - 2 * m))
        y = int(m + fy * max(0, frame.height - sh - 2 * m))
        frame.alpha_composite(s, (x, y))
        out.append(fit_within(frame, MAX_ANIM_SIDE) if n > 1 else frame)
    src = bdur if len(base) >= len(stk_frames) else stk_durs
    return frames_to_media(out, [src[i % len(src)] for i in range(n)])


def combine_media(a_bytes, b_bytes, layout):
    fa, da = load_frames(a_bytes)
    fb, db = load_frames(b_bytes)
    n = min(MAX_FRAMES, max(len(fa), len(fb)))
    out = []
    for i in range(n):
        A, B = fa[i % len(fa)], fb[i % len(fb)]
        if layout == "Side by side":
            B = B.resize((max(1, int(B.width * A.height / B.height)), A.height), LANCZOS)
            c = Image.new("RGBA", (A.width + B.width, A.height), (0, 0, 0, 255))
            c.alpha_composite(A, (0, 0))
            c.alpha_composite(B, (A.width, 0))
        elif layout == "Top / bottom":
            B = B.resize((A.width, max(1, int(B.height * A.width / B.width))), LANCZOS)
            c = Image.new("RGBA", (A.width, A.height + B.height), (0, 0, 0, 255))
            c.alpha_composite(A, (0, 0))
            c.alpha_composite(B, (0, A.height))
        else:  # Picture-in-picture
            c = A.copy()
            bw = max(16, A.width // 3)
            bh = max(1, int(B.height * bw / B.width))
            if bh > A.height * 0.6:
                bh = int(A.height * 0.6)
                bw = max(1, int(B.width * bh / B.height))
            B = B.resize((bw, bh), LANCZOS)
            m = int(A.width * 0.03)
            x, y = A.width - bw - m, A.height - bh - m
            c.alpha_composite(Image.new("RGBA", (bw + 6, bh + 6), (255, 255, 255, 255)), (x - 3, y - 3))
            c.alpha_composite(B, (x, y))
        out.append(fit_within(c, 960) if n > 1 else c)
    src = da if len(fa) >= len(fb) else db
    return frames_to_media(out, [src[i % len(src)] for i in range(n)])


def export_media(media_bytes, fmt):
    """Return (bytes, mime) for PNG / JPG / GIF downloads."""
    frames, _ = load_frames(media_bytes)
    first = frames[0]
    flat = Image.new("RGB", first.size, (255, 255, 255))
    flat.paste(first, mask=first.getchannel("A"))
    buf = io.BytesIO()
    if fmt == "PNG":
        first.save(buf, "PNG")
        return buf.getvalue(), "image/png"
    if fmt == "JPG":
        flat.save(buf, "JPEG", quality=95)
        return buf.getvalue(), "image/jpeg"
    if is_animated(media_bytes):
        return media_bytes, "image/gif"
    flat.save(buf, "GIF")
    return buf.getvalue(), "image/gif"
