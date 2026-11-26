"""
AI Text-to-Video Studio
-----------------------
Type a prompt -> get a short video.
Free backend: public Hugging Face Spaces (ZeroGPU) via gradio_client.
Optional backend: Hugging Face Inference Providers (needs credits).
"""

import random
import time
from datetime import datetime

import streamlit as st

from video_backends import generate_with_provider, generate_with_space

st.set_page_config(page_title="AI Text-to-Video Studio", page_icon="🎬", layout="wide")

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
BACKENDS = [
    "Free - Hugging Face Space (ZeroGPU)",
    "Hugging Face Inference Providers (needs credits)",
]

FREE_SPACES = {
    "LTX-Video (ZeroGPU)": "NitinBot001/Text_Image-to-Video",
    "LTX-2 (ZeroGPU)": "Lightricks/ltx-2",
    "Custom Space ID...": "custom",
}

PROVIDER_MODELS = {
    "LTX-Video": "Lightricks/LTX-Video",
    "Wan 2.1 (1.3B)": "Wan-AI/Wan2.1-T2V-1.3B",
    "HunyuanVideo": "tencent/HunyuanVideo",
    "Wan 2.2 (A14B)": "Wan-AI/Wan2.2-T2V-A14B",
    "Custom model ID...": "custom",
}
PROVIDERS = ["fal-ai", "replicate", "novita", "auto"]

STYLE_PRESETS = {
    "None": "",
    "Cinematic": "cinematic, film grain, dramatic lighting, shallow depth of field, 4k",
    "Anime": "anime style, vibrant colors, smooth animation",
    "Realistic": "photorealistic, natural lighting, highly detailed, realistic motion",
    "3D Animation": "3d animated, pixar style, soft lighting, smooth motion",
    "Fantasy": "epic fantasy, magical atmosphere, volumetric light",
    "Cyberpunk": "cyberpunk, neon lights, rainy futuristic city",
}

CAMERA_MOTION = {
    "Auto": "",
    "Static camera": "static camera",
    "Slow zoom in": "slow zoom in",
    "Slow zoom out": "slow zoom out",
    "Pan left": "camera pans left",
    "Pan right": "camera pans right",
    "Drone shot": "aerial drone shot, camera moving forward",
    "Tracking shot": "tracking shot following the subject",
}

DEFAULT_NEGATIVE = "worst quality, blurry, distorted, jittery, low resolution, watermark, text"

EXAMPLE_PROMPTS = [
    "A golden retriever running on a sunny beach, waves splashing",
    "A spaceship flying through a colorful nebula",
    "Rain falling on a neon-lit street in Tokyo at night",
    "A butterfly landing on a flower in slow motion",
]

MAX_HISTORY = 6

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
st.session_state.setdefault("history", [])
st.session_state.setdefault("prompt", "")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def secret_token() -> str:
    try:
        if "HF_TOKEN" in st.secrets:
            return st.secrets["HF_TOKEN"]
    except Exception:
        pass
    return ""


def friendly_error(err: Exception) -> str:
    msg = str(err)
    low = msg.lower()
    if "gpu quota" in low or "exceeded your" in low or "zerogpu" in low or "quota" in low:
        return ("The free GPU quota is used up. Add your Hugging Face token (it gives you your own daily "
                "free quota), wait a while, or try a different Space.")
    if "402" in low or "payment" in low or "credit" in low:
        return "Not enough Hugging Face credits for this provider. Use the free Space backend instead."
    if "401" in low or "unauthorized" in low or "invalid token" in low:
        return "Invalid Hugging Face token. Check the token in the sidebar or secrets."
    if "sleeping" in low or "paused" in low or "building" in low or "runtime" in low or "not running" in low:
        return "This Space is sleeping or restarting. Try again in a minute, or pick another Space."
    if "404" in low or "not found" in low or "could not get space" in low:
        return "That Space/model was not found. Check the ID or pick another one."
    if "timeout" in low or "too long" in low:
        return "The server took too long. Try a shorter duration or try again later."
    if "endpoint" in low:
        return msg
    return f"Generation failed: {msg}"


def build_prompt(base: str, style: str, camera: str) -> str:
    parts = [base.strip()]
    if CAMERA_MOTION[camera]:
        parts.append(CAMERA_MOTION[camera])
    if STYLE_PRESETS[style]:
        parts.append(STYLE_PRESETS[style])
    return ", ".join(parts)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")

    backend = st.selectbox("Backend", BACKENDS)
    free_mode = backend.startswith("Free")

    if secret_token():
        token = secret_token()
        st.success("HF token loaded from secrets ✅")
    else:
        token = st.text_input(
            "Hugging Face Token" + (" (recommended)" if free_mode else ""),
            type="password",
            help="Free token: huggingface.co/settings/tokens. For free Spaces it gives you your own GPU quota.",
        )

    st.divider()

    if free_mode:
        space_label = st.selectbox("Free Space", list(FREE_SPACES.keys()))
        space_id = FREE_SPACES[space_label]
        if space_id == "custom":
            space_id = st.text_input("Space ID", placeholder="owner/space-name")
        provider, model_id = None, None
    else:
        model_label = st.selectbox("Model", list(PROVIDER_MODELS.keys()))
        model_id = PROVIDER_MODELS[model_label]
        if model_id == "custom":
            model_id = st.text_input("Custom model ID", placeholder="owner/model-name")
        provider = st.selectbox("Provider", PROVIDERS)
        space_id = None

    style = st.selectbox("Style preset", list(STYLE_PRESETS.keys()))
    camera = st.selectbox("Camera motion", list(CAMERA_MOTION.keys()))
    duration = st.slider("Duration (seconds)", 2, 6, 3,
                         help="Shorter videos finish faster and use less free GPU quota.")

    with st.expander("Advanced"):
        random_seed = st.checkbox("Random seed", value=True)
        seed_value = st.number_input("Seed", 0, 2**31 - 1, 42, disabled=random_seed)
        negative = st.text_area("Negative prompt", value=DEFAULT_NEGATIVE, height=80)

    if st.button("🗑️ Clear history", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
st.title("🎬 AI Text-to-Video Studio")
st.caption("Describe a scene and let AI turn it into a short video. Free GPU backend powered by Hugging Face Spaces.")

st.write("**Try an example:**")
cols = st.columns(len(EXAMPLE_PROMPTS))
for col, example in zip(cols, EXAMPLE_PROMPTS):
    if col.button(example[:30] + "...", use_container_width=True, key=f"ex_{example}"):
        st.session_state.prompt = example

prompt = st.text_area(
    "Your prompt",
    key="prompt",
    height=100,
    placeholder="e.g. A fox running through a snowy forest at sunrise, cinematic",
)

if free_mode:
    st.info("Free GPUs are shared, so a video can take 1-5 minutes and may wait in a queue. Please be patient.")

if st.button("🎥 Generate Video", type="primary", use_container_width=True):
    if not prompt.strip():
        st.warning("Please write a prompt first.")
    elif free_mode and not space_id:
        st.warning("Please enter a Space ID.")
    elif not free_mode and not token:
        st.error("This backend needs a Hugging Face token (and credits).")
    elif not free_mode and not model_id:
        st.warning("Please enter a model ID.")
    else:
        full_prompt = build_prompt(prompt, style, camera)
        seed = random.randint(0, 2**31 - 1) if random_seed else int(seed_value)
        status_box = st.empty()
        start = time.time()

        try:
            with st.spinner("Creating your video... this can take a few minutes."):
                if free_mode:
                    video_bytes, ext = generate_with_space(
                        space_id, token, full_prompt, negative, seed, duration,
                        on_status=lambda m: status_box.info(m),
                    )
                else:
                    video_bytes = generate_with_provider(
                        token, provider, model_id, full_prompt, negative, seed
                    )
                    ext = ".mp4"
            status_box.empty()

            item = {
                "bytes": video_bytes,
                "ext": ext,
                "prompt": prompt.strip(),
                "source": space_id if free_mode else model_id,
                "seed": seed,
                "time": datetime.now().strftime("%H:%M:%S"),
            }
            st.session_state.history.insert(0, item)
            st.session_state.history = st.session_state.history[:MAX_HISTORY]

            st.success(f"Video ready in {time.time() - start:.0f}s")
            st.video(video_bytes)
            st.download_button(
                "⬇️ Download video",
                data=video_bytes,
                file_name=f"ai_video_{seed}{ext}",
                mime="video/mp4" if ext == ".mp4" else "video/webm",
                key=f"dl_new_{seed}",
                use_container_width=True,
            )
        except Exception as e:
            status_box.empty()
            st.error(friendly_error(e))
            with st.expander("Technical details (raw error)"):
                st.code(f"{type(e).__name__}: {e}")

# --------------------------------------------------------------------------
# History
# --------------------------------------------------------------------------
if st.session_state.history:
    st.divider()
    st.subheader("🖼️ Recent videos")
    gal = st.columns(2)
    for n, item in enumerate(st.session_state.history):
        with gal[n % 2]:
            st.video(item["bytes"])
            st.caption(f"**{item['prompt'][:70]}**  \n{item['source']} · seed {item['seed']} · {item['time']}")
            c1, c2 = st.columns(2)
            c1.download_button(
                "⬇️ Download",
                data=item["bytes"],
                file_name=f"ai_video_{item['seed']}{item['ext']}",
                mime="video/mp4" if item["ext"] == ".mp4" else "video/webm",
                key=f"dl_hist_{n}_{item['seed']}",
                use_container_width=True,
            )
            c2.button(
                "♻️ Reuse prompt",
                key=f"reuse_{n}",
                use_container_width=True,
                on_click=lambda p=item["prompt"]: st.session_state.update(prompt=p),
            )

st.divider()
st.caption("Tip: describe the subject, action, setting and mood. Keep videos short for faster, more reliable results.")
