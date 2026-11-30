# app.py - AI Meme & Media Studio (Streamlit)
# OpenAI image generation/editing + SerpAPI web media search + captions, stickers, filters,
# combining images/GIFs/video clips, Magic Instruction Box, UNDO/REDO, PNG/JPG/GIF export.
# Requires media_utils.py in the same folder.
import base64
import hmac
import io
import json
import os
from datetime import datetime

import requests
import streamlit as st
from openai import OpenAI
from PIL import Image, ImageOps

from media_utils import *  # noqa: F401,F403  (image/GIF/video helpers)

try:
    from serpapi import GoogleSearch  # provided by the "google-search-results" package
    SERPAPI_AVAILABLE = True
except ImportError:
    SERPAPI_AVAILABLE = False

st.set_page_config(page_title="AI Meme & Media Studio", page_icon="🎨", layout="wide")

MAX_HISTORY = 30
IMAGE_MODELS = ["gpt-image-2", "gpt-image-1.5", "gpt-image-1", "gpt-image-1-mini"]
TEXT_MODELS = ["gpt-5-mini", "gpt-4.1-mini", "gpt-4o-mini"]
SIZES = ["1024x1024", "1536x1024", "1024x1536"]
SIZE_NAMES = {"1024x1024": "Square 1024x1024", "1536x1024": "Landscape 1536x1024", "1024x1536": "Portrait 1024x1536"}
HYPERREAL = (", hyperrealistic photograph, ultra-detailed, natural lighting, sharp focus, "
             "realistic skin and material textures, shot on a full-frame DSLR")
PLANNER_SYSTEM = "\n".join([
    "You are the planning brain of 'AI Meme & Media Studio'. Convert the user's instruction into a short",
    "plan of tool steps the app will execute in order. Return ONLY a JSON object of the form:",
    '{"reply": "<one friendly sentence describing what you will do>", "steps": [{"action": "...", ...}]}',
    "Available actions (use only these, max 6 steps):",
    '- {"action":"generate","prompt":"<detailed vivid hyperrealistic image prompt>","size":"1024x1024|1536x1024|1024x1536"}',
    '- {"action":"search","query":"<web image or GIF search query>"}  (when the user wants an existing image/GIF from the web)',
    '- {"action":"ai_edit","prompt":"<how to change the current image>"}  (AI repaint; turns a GIF into a still)',
    '- {"action":"caption","top":"<TOP TEXT>","bottom":"<BOTTOM TEXT>","color":"white|yellow|black","scale":1.0}',
    '- {"action":"filter","name":"Grayscale|Sepia|Vintage|Invert|Blur|Sharpen|Posterize|Deep Fry"}',
    '- {"action":"adjust","brightness":1.0,"contrast":1.0,"saturation":1.0}  (1.0 = unchanged, range 0.2-3.0)',
    '- {"action":"rotate","degrees":90}  (clockwise: 90, 180 or 270)',
    '- {"action":"flip","direction":"horizontal|vertical"}',
    '- {"action":"sticker","prompt":"<sticker description>","position":"Top-left|Top-center|Top-right|Center|Bottom-left|Bottom-center|Bottom-right","size_pct":25}',
    '- {"action":"undo","count":1}',
    "Rules:",
    "- If canvas_state is empty and the user wants edits or captions, start with generate (or search if they asked for an existing image/GIF).",
    "- If the user wants a meme but gives no caption text, write an original, funny, short caption (max ~8 words per line).",
    "- Never put caption text inside a generate prompt; use the caption action so the text stays crisp.",
    "- Do not add steps the user did not ask for, except a generate/search needed to create a canvas.",
    "- Keep content friendly; no hateful content and no realistic images of real private individuals.",
])

# ---------------- Secrets & optional password ----------------
def get_secret(name):
    try:
        val = st.secrets.get(name, "")
    except Exception:
        val = ""
    return val or os.environ.get(name, "")

APP_PASSWORD = get_secret("APP_PASSWORD")
if APP_PASSWORD and not st.session_state.get("authed"):
    st.title("🔒 AI Meme & Media Studio")
    pw = st.text_input("Enter the app password", type="password")
    if pw and hmac.compare_digest(pw, APP_PASSWORD):
        st.session_state.authed = True
        st.rerun()
    elif pw:
        st.error("Wrong password.")
    st.stop()

# ---------------- Session state / UNDO-REDO ----------------
for _k, _v in {"history": [], "redo": [], "flash": [], "search_results": []}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

def flash(msg, kind="success"):
    st.session_state.flash.append((kind, msg))

def save_state(media_bytes, label):
    st.session_state.history.append({"bytes": media_bytes, "label": label})
    if len(st.session_state.history) > MAX_HISTORY:
        st.session_state.history.pop(0)
    st.session_state.redo.clear()
    return label

def undo(steps=1):
    undone = []
    for _ in range(max(1, steps)):
        if not st.session_state.history:
            break
        item = st.session_state.history.pop()
        st.session_state.redo.append(item)
        undone.append(item["label"])
    return undone

def redo():
    if st.session_state.redo:
        item = st.session_state.redo.pop()
        st.session_state.history.append(item)
        return item["label"]
    return None

def current_media():
    return st.session_state.history[-1]["bytes"] if st.session_state.history else None

def ingest(raw, name=""):
    return ingest_media(raw, name, st.session_state.get("clip_start", 0.0), st.session_state.get("clip_len", 5.0))

export_cached = st.cache_data(max_entries=12, show_spinner=False)(export_media)

# ---------------- OpenAI & SerpAPI ----------------
def need_client():
    if not openai_key:
        raise RuntimeError("Add your OpenAI API key in the sidebar or in Streamlit secrets.")
    return OpenAI(api_key=openai_key)

def model_chain(selected, options):
    return [selected] + [m for m in options if m != selected]

def is_model_error(e):
    s = str(e).lower()
    return any(k in s for k in ("model", "not found", "does not exist", "unsupported", "not supported"))

def decode_image(res):
    d = res.data[0]
    if getattr(d, "b64_json", None):
        return base64.b64decode(d.b64_json)
    if getattr(d, "url", None):
        r = requests.get(d.url, timeout=60)
        r.raise_for_status()
        return r.content
    raise RuntimeError("OpenAI returned no image data.")

def openai_generate(prompt, size, quality="auto", transparent=False):
    client, last = need_client(), None
    for model in model_chain(image_model, IMAGE_MODELS):
        kw = {"model": model, "prompt": prompt, "size": size, "n": 1}
        if quality != "auto":
            kw["quality"] = quality
        if transparent:
            kw["background"] = "transparent"
            kw["output_format"] = "png"
        try:
            return decode_image(client.images.generate(**kw)), model
        except Exception as e:
            last = e
            if not is_model_error(e):
                break
    raise RuntimeError(f"OpenAI image error: {last}")

def openai_edit(media_bytes, prompt):
    client, last = need_client(), None
    frames, _ = load_frames(media_bytes)
    buf = io.BytesIO()
    fit_within(frames[0], 1536).save(buf, "PNG")
    for model in model_chain(image_model, IMAGE_MODELS):
        kw = {"model": model, "image": ("canvas.png", buf.getvalue(), "image/png"), "prompt": prompt}
        if gen_quality != "auto":
            kw["quality"] = gen_quality
        try:
            return decode_image(client.images.edit(**kw)), model
        except Exception as e:
            last = e
            if not is_model_error(e):
                break
    raise RuntimeError(f"OpenAI edit error: {last}")

def chat_json(messages):
    client, last = need_client(), None
    for model in model_chain(text_model, TEXT_MODELS):
        try:
            r = client.chat.completions.create(model=model, messages=messages,
                                               response_format={"type": "json_object"})
            return json.loads(r.choices[0].message.content or "{}")
        except Exception as e:
            last = e
            if not is_model_error(e):
                break
    raise RuntimeError(f"OpenAI text error: {last}")

def serp_search(query, num=12):
    if not SERPAPI_AVAILABLE:
        raise RuntimeError("Install the 'google-search-results' package (see requirements.txt).")
    if not serpapi_key:
        raise RuntimeError("Add your SerpAPI key in the sidebar or in Streamlit secrets.")
    params = {"engine": "google_images", "q": query, "api_key": serpapi_key, "safe": "active"}
    if cc_only:
        params["tbs"] = "il:cl"  # Creative Commons licenses filter
    data = GoogleSearch(params).get_dict()
    if data.get("error"):
        raise RuntimeError(f"SerpAPI: {data['error']}")
    return [{"title": r.get("title", ""), "thumb": r.get("thumbnail"), "original": r.get("original"),
             "source": r.get("link", "")} for r in data.get("images_results", [])[:num]]

def fetch_media(url):
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (AI Meme Studio)"}, timeout=15)
    r.raise_for_status()
    return ingest(r.content, url)

# ---------------- Actions (each one = one UNDO step) ----------------
def act_generate(prompt, size=None):
    if not prompt.strip():
        raise RuntimeError("Describe the image you want to generate.")
    full = prompt + (HYPERREAL if hyperreal and "hyperreal" not in prompt.lower() else "")
    img, model = openai_generate(full, size if size in SIZES else gen_size, gen_quality)
    return save_state(ingest(img), f"Generated ({model}): {prompt[:60]}")

def act_use_result(r):
    for url in (r.get("original"), r.get("thumb")):
        if not url:
            continue
        try:
            label = save_state(fetch_media(url), f"Web media: {r.get('title', '')[:50]}")
            st.session_state.search_results = []
            return label + (f" (source: {r['source']} - check its license)" if r.get("source") else "")
        except Exception:
            continue
    raise RuntimeError("That image couldn't be downloaded. Try another result.")

def act_search_first(query):
    results = serp_search(query)
    st.session_state.search_results = results
    for r in results:
        try:
            return act_use_result(r)
        except Exception:
            continue
    raise RuntimeError(f"No downloadable results for '{query}'.")

def act_ai_edit(prompt):
    if not prompt.strip():
        raise RuntimeError("Describe the edit you want.")
    img, model = openai_edit(current_media(), prompt)
    return save_state(ingest(img), f"AI edit ({model}): {prompt[:60]}")

def act_caption(top, bottom, color="white", scale=1.0):
    if not (top or "").strip() and not (bottom or "").strip():
        raise RuntimeError("Enter a top and/or bottom caption.")
    fn = lambda f: draw_caption(draw_caption(f, top, "top", color, scale), bottom, "bottom", color, scale)
    return save_state(map_frames(current_media(), fn), f"Caption: {top} / {bottom}")

def act_filter(name):
    match = next((f for f in FILTERS if f.lower() == str(name).lower()), None)
    if not match:
        raise RuntimeError(f"Unknown filter '{name}'.")
    return save_state(map_frames(current_media(), lambda f: apply_filter(f, match)), f"Filter: {match}")

def act_adjust(b, c, s):
    clamp = lambda v: min(3.0, max(0.2, float(v)))
    b, c, s = clamp(b), clamp(c), clamp(s)
    return save_state(map_frames(current_media(), lambda f: adjust_img(f, b, c, s)),
                      f"Adjust: brightness {b:.1f}, contrast {c:.1f}, saturation {s:.1f}")

def act_rotate(deg):
    deg = int(deg) % 360
    return save_state(map_frames(current_media(), lambda f: f.rotate(-deg, expand=True)), f"Rotate {deg} deg clockwise")

def act_flip(direction):
    horiz = str(direction).lower().startswith("h")
    fn = ImageOps.mirror if horiz else ImageOps.flip
    return save_state(map_frames(current_media(), fn), f"Flip {'horizontal' if horiz else 'vertical'}")

def act_sticker_upload(raw, name, position, size_pct, rm_white):
    frames, durs = load_frames(raw)
    if rm_white:
        frames = [remove_white_bg(f) for f in frames]
    return save_state(overlay_sticker(current_media(), frames, durs, position, size_pct), f"Sticker: {name}")

def act_sticker_ai(prompt, position="Bottom-right", size_pct=25):
    if not prompt.strip():
        raise RuntimeError("Describe the sticker.")
    base = f"A single die-cut sticker of {prompt}, bold clean outlines, vibrant colors, centered, isolated"
    try:
        img, _ = openai_generate(base, "1024x1024", gen_quality, transparent=True)
        stk = Image.open(io.BytesIO(img)).convert("RGBA")
    except Exception:
        img, _ = openai_generate(base + ", on a pure plain white background", "1024x1024", gen_quality)
        stk = remove_white_bg(Image.open(io.BytesIO(img)).convert("RGBA"))
    stk = trim_transparent(stk)
    return save_state(overlay_sticker(current_media(), [stk], [100], position, int(size_pct)), f"AI sticker: {prompt[:50]}")

def act_combine(raw, name, layout):
    return save_state(combine_media(current_media(), ingest(raw, name), layout), f"Combine ({layout}) with {name}")

def plan_instruction(instruction):
    cur = current_media()
    state = {"canvas": "empty" if cur is None else ("animated GIF" if is_animated(cur) else "still image"),
             "undo_steps_available": len(st.session_state.history)}
    return chat_json([{"role": "system", "content": PLANNER_SYSTEM},
                      {"role": "user", "content": json.dumps({"instruction": instruction, "canvas_state": state})}])

def execute_step(step):
    a = str(step.get("action", "")).lower().strip()
    if a == "generate":
        return act_generate(str(step.get("prompt", "")), step.get("size"))
    if a == "search":
        return act_search_first(str(step.get("query", "")))
    if a == "undo":
        done = undo(int(step.get("count", 1) or 1))
        return ("Undid: " + ", ".join(done)) if done else "Nothing to undo"
    if current_media() is None:
        raise RuntimeError(f"'{a}' needs an image on the canvas first.")
    if a == "ai_edit":
        return act_ai_edit(str(step.get("prompt", "")))
    if a == "caption":
        return act_caption(step.get("top", ""), step.get("bottom", ""), step.get("color", "white"),
                           float(step.get("scale", 1.0) or 1.0))
    if a == "filter":
        return act_filter(step.get("name", ""))
    if a == "adjust":
        return act_adjust(step.get("brightness", 1.0), step.get("contrast", 1.0), step.get("saturation", 1.0))
    if a == "rotate":
        return act_rotate(step.get("degrees", 90))
    if a == "flip":
        return act_flip(step.get("direction", "horizontal"))
    if a == "sticker":
        return act_sticker_ai(str(step.get("prompt", "")), step.get("position", "Bottom-right"),
                              int(step.get("size_pct", 25) or 25))
    raise RuntimeError(f"Unknown action '{a}'.")

def run_action(fn, *args, spinner="Working..."):
    with st.spinner(spinner):
        try:
            flash(f"✅ {fn(*args)}")
        except Exception as e:
            flash(f"⚠️ {e}", "error")
    st.rerun()

def suggest_captions_cb():
    try:
        frames, _ = load_frames(current_media())
        b = io.BytesIO()
        fit_within(frames[0], 512).convert("RGB").save(b, "JPEG", quality=85)
        data = chat_json([
            {"role": "system", "content": "You write short, punchy, original internet meme captions. "
             'Respond in JSON: {"top": "...", "bottom": "..."}. Max 8 words each. Keep it clean.'},
            {"role": "user", "content": [
                {"type": "text", "text": "Write a meme caption for this image. Theme hint: "
                 + st.session_state.get("instruction", "")},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"
                 + base64.b64encode(b.getvalue()).decode()}}]}])
        st.session_state.cap_top = data.get("top", "")
        st.session_state.cap_bottom = data.get("bottom", "")
    except Exception as e:
        flash(f"⚠️ Caption suggestion failed: {e}", "error")

# ---------------- Sidebar ----------------
st.sidebar.header("🔑 API Keys")
openai_key = get_secret("OPENAI_API_KEY")
if openai_key:
    st.sidebar.success("OpenAI key loaded from secrets")
else:
    openai_key = st.sidebar.text_input("OpenAI API Key", type="password")
serpapi_key = get_secret("SERPAPI_API_KEY")
if serpapi_key:
    st.sidebar.success("SerpAPI key loaded from secrets")
else:
    serpapi_key = st.sidebar.text_input("SerpAPI Key", type="password")

st.sidebar.header("⚙️ Studio Settings")
image_model = st.sidebar.selectbox("Image model", IMAGE_MODELS,
                                   help="If a model isn't enabled on your account, the app falls back to the next one.")
text_model = st.sidebar.selectbox("Instruction (planner) model", TEXT_MODELS)
gen_size = st.sidebar.selectbox("Image size", SIZES, format_func=lambda s: SIZE_NAMES[s])
gen_quality = st.sidebar.selectbox("Quality", ["auto", "low", "medium", "high"])
hyperreal = st.sidebar.toggle("Hyperrealistic style boost", value=True)
cc_only = st.sidebar.toggle("Web search: Creative Commons only", value=True)

st.sidebar.header("📂 Upload Media")
up = st.sidebar.file_uploader("Image, GIF or video clip", type=IMAGE_TYPES + VIDEO_TYPES, key="base_upload")
st.sidebar.number_input("Video clip start (sec)", 0.0, 3600.0, 0.0, 0.5, key="clip_start")
st.sidebar.slider("Video clip length (sec)", 1.0, 10.0, 5.0, 0.5, key="clip_len")
if st.sidebar.button("📥 Load onto canvas", disabled=up is None, width="stretch"):
    run_action(lambda: save_state(ingest(up.getvalue(), up.name), f"Loaded {up.name}"), spinner="Loading media...")
st.sidebar.divider()
if st.sidebar.button("🗑️ Reset studio (clears history)", width="stretch"):
    st.session_state.history, st.session_state.redo, st.session_state.search_results = [], [], []
    st.rerun()

# ---------------- Main: Magic Instruction Box ----------------
st.title("🎨 AI Meme & Media Studio")
st.caption("Generate hyperrealistic images, pull in web media, combine images/GIFs/video clips, add captions, "
           "stickers & effects - then download as PNG, JPG or GIF.")
for kind, msg in st.session_state.flash:
    getattr(st, kind)(msg)
st.session_state.flash = []

instruction = st.text_area(
    "🪄 Magic Instruction Box - tell the app exactly what you want:", key="instruction", height=110,
    placeholder="e.g. Create a hyperrealistic photo of a golden retriever in a business suit at a laptop, "
                "caption it 'WHEN THE WIFI DROPS' / 'DURING THE BIG MEETING', then deep-fry it")
b1, b2, b3, b4 = st.columns(4)
run_btn = b1.button("🪄 Run Instruction", type="primary", width="stretch",
                    help="AI reads your instruction and performs every step (each step can be undone).")
gen_btn = b2.button("✨ Generate Image", width="stretch")
search_btn = b3.button("🔍 Search Web Media", width="stretch")
edit_btn = b4.button("🖌️ AI-Edit Canvas", width="stretch", disabled=current_media() is None)

if run_btn or gen_btn or search_btn or edit_btn:
    if not instruction.strip():
        st.warning("Type something in the Magic Instruction Box first.")
    elif gen_btn:
        run_action(act_generate, instruction, spinner="Creating your hyperrealistic image...")
    elif edit_btn:
        run_action(act_ai_edit, instruction, spinner="AI is editing your canvas...")
    elif search_btn:
        try:
            with st.spinner("Searching the web..."):
                st.session_state.search_results = serp_search(instruction)
            flash(f"Found {len(st.session_state.search_results)} results - pick one below.", "info")
        except Exception as e:
            flash(f"⚠️ Search error: {e}", "error")
        st.rerun()
    else:
        done = []
        with st.status("🪄 Planning your instruction...", expanded=True) as status:
            try:
                plan = plan_instruction(instruction)
                steps = [s for s in plan.get("steps", []) if isinstance(s, dict)][:8]
                if plan.get("reply"):
                    st.write("🤖 " + str(plan["reply"]))
                for i, step in enumerate(steps, 1):
                    status.update(label=f"Step {i}/{len(steps)}: {step.get('action')}...")
                    done.append(execute_step(step))
                    st.write(f"✅ {done[-1]}")
                if done:
                    flash("🪄 Done - " + " -> ".join(done))
                else:
                    flash("The AI didn't find anything to do. Try rephrasing.", "warning")
            except Exception as e:
                msg = f"⚠️ Instruction stopped: {e}"
                if done:
                    msg += f" (completed {len(done)} step(s) - use UNDO to revert them)"
                flash(msg, "error")
        st.rerun()

if st.session_state.search_results:
    with st.expander(f"🔍 Search results ({len(st.session_state.search_results)}) - click one to load it",
                     expanded=True):
        cols = st.columns(4)
        for i, r in enumerate(st.session_state.search_results):
            with cols[i % 4]:
                if r.get("thumb"):
                    st.image(r["thumb"], width="stretch")
                st.caption((r.get("title") or "")[:60])
                if st.button("Use this", key=f"use_{i}", width="stretch"):
                    run_action(act_use_result, r, spinner="Downloading media...")
        if st.button("Close results"):
            st.session_state.search_results = []
            st.rerun()

st.divider()

# ---------------- Canvas & editing workspace ----------------
cur = current_media()
no_canvas = cur is None
left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("🖼️ Live Preview Canvas")
    if cur:
        st.image(cur, width="stretch")
        st.caption(media_info(cur))
    else:
        st.info("Your canvas is empty! Use the Magic Instruction Box, generate an image, search the web, or upload a file.")
    u1, u2 = st.columns(2)
    if u1.button("↩️ UNDO", type="primary", width="stretch", disabled=not st.session_state.history):
        flash(f"↩️ Undid: {undo()[0]}", "info")
        st.rerun()
    if u2.button("↪️ REDO", width="stretch", disabled=not st.session_state.redo):
        flash(f"↪️ Redid: {redo()}", "info")
        st.rerun()
    with st.expander(f"🕘 Edit history ({len(st.session_state.history)} steps)"):
        for i, item in enumerate(st.session_state.history, 1):
            mark = " 👈 current" if i == len(st.session_state.history) else ""
            st.write(f"{i}. {item['label']}{mark}")

with right:
    t_cap, t_stk, t_fx, t_cmb = st.tabs(["✏️ Captions", "😎 Stickers", "🎛️ Visual Edits", "🧩 Combine"])

    with t_cap:
        st.text_input("Top caption", key="cap_top", placeholder="WHEN THE CODE WORKS")
        st.text_input("Bottom caption", key="cap_bottom", placeholder="ON THE FIRST TRY")
        c1, c2 = st.columns(2)
        cap_color = c1.selectbox("Text color", list(CAPTION_COLORS), format_func=str.title)
        cap_scale = c2.slider("Text size", 0.5, 2.0, 1.0, 0.1)
        st.button("🤖 Suggest funny captions", width="stretch", disabled=no_canvas, on_click=suggest_captions_cb)
        if st.button("Apply captions", width="stretch", disabled=no_canvas):
            run_action(act_caption, st.session_state.cap_top, st.session_state.cap_bottom, cap_color, cap_scale,
                       spinner="Adding captions...")

    with t_stk:
        mode = st.radio("Sticker source", ["Upload", "AI-generate"], horizontal=True)
        c1, c2 = st.columns(2)
        pos = c1.selectbox("Position", list(POSITIONS), index=6)
        size_pct = c2.slider("Size (% of width)", 5, 60, 25)
        if mode == "Upload":
            sf = st.file_uploader("Sticker (PNG w/ transparency, JPG, GIF, WEBP)", type=IMAGE_TYPES, key="stk_file")
            rm = st.checkbox("Remove white background")
            if st.button("Add sticker", width="stretch", disabled=no_canvas or sf is None):
                run_action(act_sticker_upload, sf.getvalue(), sf.name, pos, size_pct, rm, spinner="Adding sticker...")
        else:
            sp = st.text_input("Describe the sticker", placeholder="pixelated 'deal with it' sunglasses")
            if st.button("Generate & add sticker", width="stretch", disabled=no_canvas or not sp):
                run_action(act_sticker_ai, sp, pos, size_pct, spinner="Generating sticker...")

    with t_fx:
        filt = st.selectbox("Filter", FILTERS)
        if st.button("Apply filter", width="stretch", disabled=no_canvas):
            run_action(act_filter, filt, spinner="Applying filter...")
        st.markdown("**Adjustments**")
        br = st.slider("Brightness", 0.2, 2.0, 1.0, 0.05)
        co = st.slider("Contrast", 0.2, 2.0, 1.0, 0.05)
        sa = st.slider("Saturation", 0.0, 3.0, 1.0, 0.05)
        if st.button("Apply adjustments", width="stretch", disabled=no_canvas):
            run_action(act_adjust, br, co, max(0.2, sa), spinner="Adjusting...")
        st.markdown("**Transform**")
        r1, r2, r3, r4 = st.columns(4)
        if r1.button("⟲ 90°", width="stretch", disabled=no_canvas):
            run_action(act_rotate, 270)
        if r2.button("⟳ 90°", width="stretch", disabled=no_canvas):
            run_action(act_rotate, 90)
        if r3.button("⇋ Flip", width="stretch", disabled=no_canvas):
            run_action(act_flip, "horizontal")
        if r4.button("⇵ Flip", width="stretch", disabled=no_canvas):
            run_action(act_flip, "vertical")

    with t_cmb:
        st.caption("Combine the canvas with another image, GIF, or video clip (GIFs/videos stay animated).")
        of = st.file_uploader("Second media", type=IMAGE_TYPES + VIDEO_TYPES, key="cmb_file")
        layout = st.selectbox("Layout", ["Side by side", "Top / bottom", "Picture-in-picture"])
        if st.button("Combine", width="stretch", disabled=no_canvas or of is None):
            run_action(act_combine, of.getvalue(), of.name, layout, spinner="Combining media...")

    st.divider()
    st.subheader("💾 Export & Download")
    fmt = st.radio("Download format", ["PNG", "JPG", "GIF"], horizontal=True)
    if cur:
        if is_animated(cur) and fmt != "GIF":
            st.caption("ℹ️ PNG/JPG are still formats - the first frame is exported. Choose GIF to keep the animation.")
        data, mime = export_cached(cur, fmt)
        st.download_button(f"⬇️ Download as {fmt}", data=data, mime=mime, type="primary", width="stretch",
                           file_name=f"ai_meme_{datetime.now():%Y%m%d_%H%M%S}.{fmt.lower()}")
    else:
        st.button("⬇️ Download", disabled=True, width="stretch")
