import streamlit as st
from openai import OpenAI
from serpapi import GoogleSearch
from PIL import Image, ImageDraw, ImageFont, ImageSequence
import requests
import io
import base64
import tempfile
import os

# Try importing MoviePy for video clip conversion
try:
    from moviepy.editor import VideoFileClip
    MOVIEPY_AVAILABLE = True
except ImportError:
    MOVIEPY_AVAILABLE = False

st.set_page_config(page_title="AI Meme & Media Studio", layout="wide")
st.title("🎨 AI Meme & Media Studio")

# 1. Initialize API Clients safely from Streamlit Secrets or Sidebar
openai_key = st.secrets.get("OPENAI_API_KEY", st.sidebar.text_input("OpenAI API Key", type="password"))
serpapi_key = st.secrets.get("SERPAPI_API_KEY", st.sidebar.text_input("SerpAPI Key", type="password"))

client = OpenAI(api_key=openai_key) if openai_key else None

# 2. Initialize Session State for the UNDO Backpack
# Each item in history is a tuple: (bytes_data, format_extension) e.g. (b"...", "PNG")
if "history" not in st.session_state:
    st.session_state.history = []

def save_state(media_bytes, ext):
    """Saves a snapshot to the UNDO stack."""
    st.session_state.history.append((media_bytes, ext.upper()))

def undo_last_action():
    """Reverts to the previous state in the UNDO stack."""
    if len(st.session_state.history) > 1:
        st.session_state.history.pop()
    elif len(st.session_state.history) == 1:
        st.session_state.history.clear()

def get_current_media():
    """Returns the latest (bytes, ext) or (None, None)."""
    if st.session_state.history:
        return st.session_state.history[-1]
    return None, None
def draw_meme_text(img, top_text="", bottom_text=""):
    """Draws classic meme text with a black outline onto a single PIL Image."""
    img = img.convert("RGBA")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    font_size = max(24, int(h / 11))
    
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except IOError:
        font = ImageFont.load_default()

    def draw_outlined(text, y_pos):
        if not text:
            return
        text = text.upper()
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        x = max(10, (w - text_w) // 2)
        
        # Draw black outline
        outline = max(2, font_size // 15)
        for dx in range(-outline, outline + 1):
            for dy in range(-outline, outline + 1):
                draw.text((x + dx, y_pos + dy), text, font=font, fill="black")
        # Draw white inner text
        draw.text((x, y_pos), text, font=font, fill="white")

    draw_outlined(top_text, int(h * 0.04))
    draw_outlined(bottom_text, int(h * 0.84))
    return img

def apply_edits_to_media(media_bytes, ext, top_text, bottom_text, sticker_bytes=None):
    """Applies captions and optional sticker to both static images and animated GIFs."""
    buf = io.BytesIO(media_bytes)
    img = Image.open(buf)
    
    sticker = None
    if sticker_bytes:
        sticker = Image.open(io.BytesIO(sticker_bytes)).convert("RGBA")

    frames = []
    durations = []

    for frame in ImageSequence.Iterator(img):
        durations.append(frame.info.get("duration", 100))
        edited_frame = draw_meme_text(frame.copy(), top_text, bottom_text)
        
        if sticker:
            # Resize sticker to 25% of base width and place in bottom-right
            sw = max(40, edited_frame.width // 4)
            sh = int(sticker.height * (sw / sticker.width))
            resized_sticker = sticker.resize((sw, sh), Image.Resampling.LANCZOS)
            pos = (edited_frame.width - sw - 15, edited_frame.height - sh - 15)
            edited_frame.paste(resized_sticker, pos, resized_sticker)
            
        frames.append(edited_frame)

    out_buf = io.BytesIO()
    if len(frames) > 1 or ext == "GIF":
        frames[0].save(
            out_buf,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0
        )
        return out_buf.getvalue(), "GIF"
    else:
        frames[0].convert("RGB").save(out_buf, format="PNG")
        return out_buf.getvalue(), "PNG"
# --- SIDEBAR CONTROLS ---
st.sidebar.header("⚙️ Studio Settings")
model_choice = st.sidebar.selectbox(
    "Select OpenAI Image Model:",
    options=["gpt-image-1", "dall-e-3"],
    format_func=lambda x: "GPT Image (gpt-image-1)" if x == "gpt-image-1" else "DALL-E 3 (dall-e-3)"
)

st.sidebar.divider()
st.sidebar.subheader("📂 Upload Media (Image, GIF, Video)")
uploaded_file = st.sidebar.file_uploader("Upload base media", type=["png", "jpg", "jpeg", "gif", "mp4", "mov"])
if uploaded_file and st.sidebar.button("Load Uploaded Media"):
    file_ext = uploaded_file.name.split(".")[-1].upper()
    raw_bytes = uploaded_file.read()
    
    if file_ext in ["MP4", "MOV"]:
        if MOVIEPY_AVAILABLE:
            with st.spinner("Converting video clip to animated GIF..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext.lower()}") as tmp_vid:
                    tmp_vid.write(raw_bytes)
                    tmp_vid_path = tmp_vid.name
                tmp_gif_path = tmp_vid_path + ".gif"
                clip = VideoFileClip(tmp_vid_path).subclip(0, min(5, VideoFileClip(tmp_vid_path).duration))
                clip.resize(width=480).write_gif(tmp_gif_path, fps=10)
                with open(tmp_gif_path, "rb") as f:
                    save_state(f.read(), "GIF")
                os.remove(tmp_vid_path)
                os.remove(tmp_gif_path)
        else:
            st.sidebar.error("MoviePy not installed. Please upload PNG, JPG, or GIF.")
    else:
        save_state(raw_bytes, "GIF" if file_ext == "GIF" else "PNG")
    st.rerun()

# --- MAIN PROMPT & SEARCH BAR ---
col_prompt, col_actions = st.columns([3, 1])

with col_prompt:
    user_prompt = st.text_input(
        "🪄 Magic Instruction Box (Tell the app what to generate or find):",
        placeholder="e.g., A hyperrealistic astronaut cat eating a taco on Mars"
    )

with col_actions:
    st.write("") # Spacing alignment
    st.write("")
    gen_btn = st.button("✨ Generate AI Image", use_container_width=True)
    search_btn = st.button("🔍 Search Public Media", use_container_width=True)

# Handle OpenAI Generation
if gen_btn:
    if not client:
        st.error("Please enter your OpenAI API Key in the sidebar or secrets!")
    elif not user_prompt:
        st.warning("Please type a prompt in the Magic Instruction Box first.")
    else:
        with st.spinner(f"Creating hyperrealistic image using {model_choice}..."):
            try:
                if model_choice == "dall-e-3":
                    res = client.images.generate(
                        model="dall-e-3",
                        prompt=user_prompt,
                        size="1024x1024",
                        response_format="b64_json"
                    )
                    img_bytes = base64.b64decode(res.data[0].b64_json)
                else:
                    res = client.images.generate(
                        model="gpt-image-1",
                        prompt=user_prompt,
                        size="1024x1024"
                    )
                    img_bytes = base64.b64decode(res.data[0].b64_json)
                save_state(img_bytes, "PNG")
                st.rerun()
            except Exception as e:
                st.error(f"OpenAI Error: {e}")

# Handle SerpAPI Public Domain / Creative Commons Image & GIF Search
if search_btn:
    if not serpapi_key:
        st.error("Please enter your SerpAPI Key in the sidebar or secrets!")
    elif not user_prompt:
        st.warning("Please type what you want to search for in the Magic Instruction Box.")
    else:
        with st.spinner("Searching for public domain images & GIFs..."):
            try:
                params = {
                    "engine": "google_images",
                    "q": f"{user_prompt} public domain meme OR gif",
                    "tbs": "il:cl", # Filter for Creative Commons / Public Domain licenses
                    "api_key": serpapi_key
                }
                search = GoogleSearch(params)
                results = search.get_dict().get("images_results", [])
                if results:
                    img_url = results[0]["original"]
                    resp = requests.get(img_url, timeout=10)
                    ext = "GIF" if "gif" in img_url.lower() else "PNG"
                    save_state(resp.content, ext)
                    st.rerun()
                else:
                    st.warning("No public domain matches found. Try a simpler search term!")
            except Exception as e:
                st.error(f"Search Error: {e}")
st.divider()

# --- CANVAS & EDITING WORKSPACE ---
left_col, right_col = st.columns([2, 1])

current_bytes, current_ext = get_current_media()

with left_col:
    st.subheader("🖼️ Live Preview Canvas")
    if current_bytes:
        st.image(current_bytes, use_container_width=True)
    else:
        st.info("Your canvas is empty! Generate an AI image, search public media, or upload a file to begin.")

with right_col:
    st.subheader("✏️ Meme Title, Captions & Stickers")
    
    top_caption = st.text_input("Top Title / Caption:", placeholder="WHEN THE CODE WORKS")
    bottom_caption = st.text_input("Bottom Caption:", placeholder="ON THE FIRST TRY")
    sticker_file = st.file_uploader("Add Overlay Sticker (PNG/JPG):", type=["png", "jpg", "jpeg"])
    
    if st.button("🎨 Apply Edits to Canvas", use_container_width=True, disabled=(current_bytes is None)):
        with st.spinner("Applying captions & stickers..."):
            s_bytes = sticker_file.read() if sticker_file else None
            new_bytes, new_ext = apply_edits_to_media(
                current_bytes, current_ext, top_caption, bottom_caption, s_bytes
            )
            save_state(new_bytes, new_ext)
            st.rerun()

    st.divider()
    
    # UNDO BUTTON
    undo_disabled = len(st.session_state.history) == 0
    if st.button("↩️ UNDO Last Action", use_container_width=True, disabled=undo_disabled):
        undo_last_action()
        st.rerun()

    st.divider()

    # DOWNLOAD SECTION (GIF, JPG, or PNG)
    st.subheader("💾 Export & Download")
    export_format = st.selectbox("Choose Download Format:", ["PNG", "JPG", "GIF"])
    
    if current_bytes:
        # Convert current media to requested export format
        export_buf = io.BytesIO()
        pil_img = Image.open(io.BytesIO(current_bytes))
        
        if export_format == "PNG":
            pil_img.convert("RGBA").save(export_buf, format="PNG")
            mime_type = "image/png"
        elif export_format == "JPG":
            pil_img.convert("RGB").save(export_buf, format="JPEG", quality=95)
            mime_type = "image/jpeg"
        else: # GIF
            if current_ext == "GIF":
                export_buf = io.BytesIO(current_bytes)
            else:
                pil_img.convert("RGB").save(export_buf, format="GIF")
            mime_type = "image/gif"

        st.download_button(
            label=f"⬇️ Download as {export_format}",
            data=export_buf.getvalue(),
            file_name=f"ai_meme.{export_format.lower()}",
            mime=mime_type,
            use_container_width=True
        )
