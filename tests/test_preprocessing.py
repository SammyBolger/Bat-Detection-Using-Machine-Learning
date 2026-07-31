# minimal tests for the preprocessing/parsing functions in make_spectrograms.py
# these only exercise the pure functions -- no data/, output/, or model files needed

import numpy as np
from PIL import Image

from make_spectrograms import make_spectrogram, find_wav_files, FREQ_MIN, WINDOW_SEC


def test_make_spectrogram_returns_224_grayscale_image_in_range():
    # a plain tone somewhere in the bat call band, at a realistic AudioMoth sample rate
    sr = 192000
    t = np.linspace(0, WINDOW_SEC, int(WINDOW_SEC * sr), endpoint=False)
    chunk = 0.5 * np.sin(2 * np.pi * 40000 * t)

    img = make_spectrogram(chunk, sr)

    assert isinstance(img, Image.Image)
    assert img.mode == "L"
    assert img.size == (224, 224)

    arr = np.array(img)
    assert arr.dtype == np.uint8
    assert arr.min() >= 0 and arr.max() <= 255


def test_make_spectrogram_returns_none_when_sample_rate_too_low():
    # nyquist frequency (sr / 2) has to reach FREQ_MIN for any bin to survive
    # the bat-range filter -- a low sample rate means every bin gets cut
    sr = 2000
    assert sr / 2 < FREQ_MIN
    chunk = np.zeros(sr // 2)

    assert make_spectrogram(chunk, sr) is None


def test_find_wav_files_recursive_and_case_insensitive(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("not audio")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.WAV").write_bytes(b"")
    (sub / "readme.md").write_text("ignore me")

    found = find_wav_files(str(tmp_path))
    found_names = sorted(f.replace("\\", "/").split("/")[-1] for f in found)

    assert found_names == ["a.wav", "b.WAV"]
