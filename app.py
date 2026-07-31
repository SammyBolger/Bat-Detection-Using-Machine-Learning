# gradio demo for the trained bat-call classifier
#
# takes an uploaded WAV (or one of the bundled samples/ files), slices it into
# the same 0.5s windows make_spectrograms.py uses, turns each window into a
# spectrogram with the real make_spectrogram() function (imported, not
# reimplemented), and runs models/bat_model.keras on each one.
#
# this is inference only -- it doesn't touch training code, and it doesn't
# localize a call within a window, it just classifies each whole 0.5s window
# as bat or no-bat with a confidence score, same as the model was trained to do.

import os
import numpy as np
import soundfile as sf
import gradio as gr
from PIL import ImageOps
from tensorflow import keras

from make_spectrograms import make_spectrogram, FREQ_MIN, FREQ_MAX, WINDOW_SEC

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "models", "bat_model.keras")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")

# same red/blue convention used in train_cnn.py's plots
BAT_COLOR = "#6b1a1a"
NOBAT_COLOR = "#1a4a6b"

print("loading models/bat_model.keras ...")
model = keras.models.load_model(MODEL_PATH)
print("model loaded.")


def chunk_audio(audio, sr):
    # same 0.5s windowing make_spectrograms.process_folder() uses, so
    # inference sees the exact slice size the model was trained on
    window_samples = int(WINDOW_SEC * sr)
    if window_samples == 0:
        return
    n_windows = len(audio) // window_samples
    for w in range(n_windows):
        start = w * window_samples
        yield audio[start:start + window_samples]


def prepare_for_model(img):
    # mirrors train_cnn.py's load_image(): grayscale -> rgb -> float32.
    # mobilenetv2's own preprocess_input runs inside the loaded model itself,
    # so this just needs to match the raw 0-255 float32 range training used.
    arr = np.array(img, dtype=np.float32)
    arr = np.stack([arr, arr, arr], axis=-1)
    return arr


def label_tile(img, prob):
    is_bat = prob >= 0.5
    color = BAT_COLOR if is_bat else NOBAT_COLOR
    tile = ImageOps.expand(img.convert("RGB"), border=10, fill=color)
    caption = f"{'bat' if is_bat else 'no bat'}  ({prob * 100:.1f}%)"
    return tile, caption


def run_detection(wav_path):
    if not wav_path:
        return [], "Upload a WAV file or pick one of the bundled samples below first."

    try:
        audio, sr = sf.read(wav_path)
    except Exception as e:
        return [], f"Couldn't read that file: {e}"

    # audiomoth records stereo sometimes, same handling as make_spectrograms.py
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr < 36000:
        return [], (
            f"Sample rate is {sr} Hz, which is too low to capture the "
            f"{FREQ_MIN // 1000}-{FREQ_MAX // 1000} kHz bat call range "
            f"(need at least 36 kHz, same rule make_spectrograms.py uses)."
        )

    tiles = []
    probs = []

    for chunk in chunk_audio(audio, sr):
        img = make_spectrogram(chunk, sr)
        if img is None:
            continue
        batch = prepare_for_model(img)[np.newaxis, ...]
        prob = float(model.predict(batch, verbose=0)[0][0])
        tiles.append(label_tile(img, prob))
        probs.append(prob)

    if not probs:
        return [], "No usable 0.5s windows were found in this recording."

    n_bat = sum(1 for p in probs if p >= 0.5)
    summary = (
        f"**{len(probs)} chunks analyzed** ({WINDOW_SEC}s each)  \n"
        f"**{n_bat} flagged as bat calls**, {len(probs) - n_bat} as no-bat  \n"
        f"**Highest bat confidence:** {max(probs) * 100:.1f}%"
    )
    return tiles, summary


def find_sample_wavs():
    if not os.path.isdir(SAMPLES_DIR):
        return []
    return sorted(
        os.path.join(SAMPLES_DIR, f)
        for f in os.listdir(SAMPLES_DIR)
        if f.lower().endswith(".wav")
    )


with gr.Blocks(title="Bat Echolocation Detector") as demo:
    gr.Markdown(
        "# Bat Echolocation Detector\n"
        "Upload a WAV recording (or pick a bundled sample below) to slice it into "
        "0.5s windows, generate a spectrogram for each window the same way "
        "`make_spectrograms.py` does, and classify each one with the trained "
        "MobileNetV2 model.\n\n"
        "Each tile below is one full 0.5s window, colored red for a detected "
        "bat call and blue for no-bat -- this is chunk-level classification, "
        "not localization of a call within a chunk."
    )

    audio_in = gr.Audio(type="filepath", label="Upload WAV")

    sample_paths = find_sample_wavs()
    if sample_paths:
        gr.Examples(examples=sample_paths, inputs=audio_in, label="Or try a bundled sample")

    run_btn = gr.Button("Run Detection", variant="primary")
    summary_out = gr.Markdown()
    gallery_out = gr.Gallery(label="Spectrogram chunks", columns=4, height="auto")

    run_btn.click(fn=run_detection, inputs=audio_in, outputs=[gallery_out, summary_out])


if __name__ == "__main__":
    demo.launch()
