# streamlit demo for the bat call classifier
#
# takes a wav (upload one or pick from samples/), slices it into the same
# 0.5 second windows make_spectrograms.py uses, builds a spectrogram from each
# window with make_spectrogram() from that same file, and runs the trained
# model on each one to get a bat / no-bat prediction with a confidence score.
#
# inference only, no training here.
#
# themed with concordia's maroon (#71103D) and gold (#FDD719) plus a dark
# background so it reads like nighttime, since that's when bats are out

import io
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import streamlit as st
from PIL import ImageOps

from make_spectrograms import FREQ_MAX, FREQ_MIN, WINDOW_SEC, make_spectrogram

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "bat_model.keras"
SAMPLES_DIR = BASE_DIR / "samples"

MAROON = "#71103D"
GOLD = "#FDD719"
OLIVE = "#59843C"
DUSK_BG = "#140309"
CARD_BG = "#25091A"
TEXT = "#F5E9D3"


st.set_page_config(
    page_title="Bat Echolocation Detector",
    page_icon="🦇",
    layout="wide",
    initial_sidebar_state="expanded",
)


# cache the model so it only loads once per session
# without this, streamlit reloads the model on every interaction and eats
# through the free tier's memory limit really fast
@st.cache_resource(show_spinner="loading the model...")
def load_model():
    from tensorflow import keras
    return keras.models.load_model(str(MODEL_PATH))


@st.cache_data
def list_sample_wavs():
    if not SAMPLES_DIR.is_dir():
        return []
    return sorted(str(p) for p in SAMPLES_DIR.glob("*.wav"))


def chunk_audio(audio, sr):
    # same 0.5 second windowing make_spectrograms.process_folder() uses,
    # so inference sees exactly the slice size the model was trained on
    window_samples = int(WINDOW_SEC * sr)
    if window_samples == 0:
        return
    n_windows = len(audio) // window_samples
    for w in range(n_windows):
        start = w * window_samples
        yield audio[start:start + window_samples]


def prepare_for_model(img):
    # grayscale to rgb float32, matches how train_cnn.py fed images to the model
    # mobilenetv2's preprocess_input is baked into the saved model, so we just
    # need the raw 0-255 float32 range training used
    arr = np.array(img, dtype=np.float32)
    return np.stack([arr, arr, arr], axis=-1)


def border_tile(img, is_bat):
    # maroon border for a bat chunk, olive for no-bat
    # makes the gallery scannable at a glance
    color = MAROON if is_bat else OLIVE
    return ImageOps.expand(img.convert("RGB"), border=8, fill=color)


def read_audio(source):
    # source can be a file path (bundled sample) or raw bytes (from uploader)
    if isinstance(source, (str, os.PathLike)):
        audio, sr = sf.read(source)
    else:
        audio, sr = sf.read(io.BytesIO(source))
    # audiomoth records stereo sometimes, average to mono if so
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


def run_inference(audio, sr, model):
    # walk through 0.5s chunks, build a spectrogram for each, predict,
    # keep the tile + probability for the gallery
    tiles = []
    probs = []
    for chunk in chunk_audio(audio, sr):
        img = make_spectrogram(chunk, sr)
        if img is None:
            continue
        batch = prepare_for_model(img)[np.newaxis, ...]
        prob = float(model.predict(batch, verbose=0)[0][0])
        tiles.append((img, prob))
        probs.append(prob)
    return tiles, probs


def inject_css():
    st.markdown(
        f"""
        <style>
          .stApp {{
            background:
              radial-gradient(circle at 20% 0%, rgba(113, 16, 61, 0.35) 0%, transparent 45%),
              radial-gradient(circle at 90% 100%, rgba(253, 215, 25, 0.08) 0%, transparent 40%),
              {DUSK_BG};
          }}
          .bat-title {{
            font-size: 2.6rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            color: {GOLD};
          }}
          .bat-subtitle {{
            color: {TEXT};
            opacity: 0.75;
            margin-top: 0.25rem;
            margin-bottom: 1.25rem;
            font-size: 1rem;
          }}
          .bat-card {{
            background: {CARD_BG};
            border: 1px solid rgba(253, 215, 25, 0.18);
            border-radius: 14px;
            padding: 1.1rem 1.3rem;
            margin-bottom: 1rem;
          }}
          .result-banner {{
            border-radius: 16px;
            padding: 1.4rem 1.6rem;
            display: flex;
            align-items: center;
            gap: 1rem;
            font-size: 1.35rem;
            font-weight: 700;
            margin-bottom: 1.2rem;
            border: 2px solid {GOLD};
          }}
          .result-banner.bat {{
            background: linear-gradient(135deg, {MAROON} 0%, #4a0925 100%);
            color: {GOLD};
          }}
          .result-banner.nobat {{
            background: linear-gradient(135deg, #1a3d13 0%, #0d2109 100%);
            color: {TEXT};
            border-color: {OLIVE};
          }}
          .result-banner .icon {{
            font-size: 2.2rem;
            line-height: 1;
          }}
          .stButton > button {{
            background: {GOLD};
            color: {MAROON};
            font-weight: 700;
            border: none;
            border-radius: 10px;
            padding: 0.55rem 1.2rem;
          }}
          .stButton > button:hover {{
            background: #ffe650;
            color: {MAROON};
          }}
          .stProgress > div > div > div > div {{
            background: linear-gradient(90deg, {MAROON}, {GOLD});
          }}
          [data-testid="stMetricValue"] {{
            color: {GOLD};
          }}
          .sidebar-credit {{
            font-size: 0.78rem;
            color: {TEXT};
            opacity: 0.55;
            margin-top: 2rem;
            border-top: 1px solid rgba(253, 215, 25, 0.15);
            padding-top: 0.8rem;
          }}
          .tile-caption {{
            text-align: center;
            font-size: 0.82rem;
            color: {TEXT};
            opacity: 0.8;
            margin-top: 0.2rem;
            margin-bottom: 0.6rem;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:0.75rem;">
          <span style="font-size:2.6rem;">🦇</span>
          <div>
            <p class="bat-title">Bat Echolocation Detector</p>
            <p class="bat-subtitle">
              MobileNetV2 transfer-learned on ultrasonic AudioMoth recordings ·
              96.4% validation accuracy
            </p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_banner(probs):
    if not probs:
        st.markdown(
            '<div class="result-banner nobat">'
            '<span class="icon">⚠️</span>'
            'No usable 0.5s windows were found in this recording.'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    peak = max(probs)
    n_bat = sum(1 for p in probs if p >= 0.5)
    if n_bat > 0:
        st.markdown(
            f'<div class="result-banner bat">'
            f'<span class="icon">🦇</span>'
            f'Bat calls detected &nbsp;·&nbsp; '
            f'{n_bat} of {len(probs)} chunks &nbsp;·&nbsp; '
            f'peak confidence {peak * 100:.1f}%'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="result-banner nobat">'
            f'<span class="icon">🌙</span>'
            f'No bat calls detected &nbsp;·&nbsp; '
            f'{len(probs)} chunks analyzed &nbsp;·&nbsp; '
            f'peak bat-likeness {peak * 100:.1f}%'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_metrics(probs):
    n = len(probs)
    n_bat = sum(1 for p in probs if p >= 0.5)
    peak = max(probs) if probs else 0.0
    c1, c2, c3 = st.columns(3)
    c1.metric("Chunks analyzed", n)
    c2.metric("Flagged as bat", n_bat)
    c3.metric("Peak confidence", f"{peak * 100:.1f}%")
    st.progress(min(max(peak, 0.0), 1.0), text=f"Peak bat probability across chunks")


def render_gallery(tiles):
    st.markdown("#### Per-chunk spectrograms")
    st.caption(
        "Each tile is one 0.5-second window. Maroon border = model classified "
        "as a bat call; olive border = no bat. Frequency axis: 18–80 kHz "
        "(the bat call range)."
    )
    cols_per_row = 4
    for row_start in range(0, len(tiles), cols_per_row):
        row = tiles[row_start:row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, (img, prob) in zip(cols, row):
            is_bat = prob >= 0.5
            with col:
                st.image(border_tile(img, is_bat), use_column_width=True)
                label = "bat" if is_bat else "no bat"
                st.markdown(
                    f'<p class="tile-caption">{label} · {prob * 100:.1f}%</p>',
                    unsafe_allow_html=True,
                )


def sidebar_inputs():
    with st.sidebar:
        st.markdown("### 🎧 Input")
        source = st.radio(
            "Source",
            ["Bundled sample", "Upload WAV"],
            label_visibility="collapsed",
        )

        wav_bytes = None
        wav_label = None

        if source == "Bundled sample":
            samples = list_sample_wavs()
            if not samples:
                st.warning("No sample WAVs found in samples/.")
            else:
                choice = st.selectbox(
                    "Pick a bundled sample",
                    samples,
                    format_func=lambda p: Path(p).name,
                )
                wav_bytes = Path(choice).read_bytes()
                wav_label = Path(choice).name
        else:
            upload = st.file_uploader(
                "Upload a WAV recording",
                type=["wav"],
                help=(
                    f"Must be ≥ 36 kHz sample rate to capture the "
                    f"{FREQ_MIN // 1000}–{FREQ_MAX // 1000} kHz bat range."
                ),
            )
            if upload is not None:
                wav_bytes = upload.getvalue()
                wav_label = upload.name

        run = st.button(
            "▶  Run Detection",
            type="primary",
            use_container_width=True,
            disabled=wav_bytes is None,
        )

        st.markdown(
            '<div class="sidebar-credit">'
            'Built for the Concordia Bat Project · '
            'Independent Study in Data Science & Machine Learning · '
            'Spring 2026'
            '</div>',
            unsafe_allow_html=True,
        )
        return wav_bytes, wav_label, run


def main():
    inject_css()
    render_header()
    wav_bytes, wav_label, run = sidebar_inputs()

    if not run:
        with st.container():
            st.markdown('<div class="bat-card">', unsafe_allow_html=True)
            st.markdown(
                "#### How it works\n"
                "1. Your WAV is sliced into 0.5-second windows.\n"
                "2. Each window becomes a 224×224 grayscale spectrogram "
                f"clipped to the {FREQ_MIN // 1000}–{FREQ_MAX // 1000} kHz "
                "bat call range and normalized to a fixed dB scale.\n"
                "3. A MobileNetV2 CNN (transfer-learned on ~26,500 AudioMoth "
                "spectrograms) classifies each window as **bat** or **no bat** "
                "with a confidence score.\n\n"
                "Pick a bundled sample or upload your own WAV in the sidebar, "
                "then click **Run Detection**."
            )
            st.markdown('</div>', unsafe_allow_html=True)
        return

    try:
        audio, sr = read_audio(wav_bytes)
    except Exception as e:
        st.error(f"Couldn't read that WAV: {e}")
        return

    if sr < 36000:
        st.error(
            f"Sample rate is {sr} Hz, which is too low to capture the "
            f"{FREQ_MIN // 1000}–{FREQ_MAX // 1000} kHz bat call range "
            f"(need at least 36 kHz)."
        )
        return

    model = load_model()

    with st.spinner(f"Running inference on {wav_label}…"):
        tiles, probs = run_inference(audio, sr, model)

    render_result_banner(probs)
    if probs:
        render_metrics(probs)
        render_gallery(tiles)


if __name__ == "__main__":
    main()
