# reads wav files from data/echolocation_calls/ and data/no_bat_noise/
# cuts each file into 0.5 second chunks
# turns each chunk into a spectrogram image and saves it to output/spectrograms/
#
# following the concordia bat project report methodology:
# - only look at 18-80 khz because that's where bat calls actually show up
# - normalize every image the exact same way so the model isn't just
#   learning "is this image generally bright or dark"
# - save as 224x224 grayscale png because that's what mobilenetv2 expects

import os
import numpy as np
import scipy.signal
import soundfile as sf
from PIL import Image

# bat calls live between 18 and 80 khz based on the report
# anything outside this range we don't care about
FREQ_MIN = 18000
FREQ_MAX = 80000

# decibel range from the report
# really important to clip every image to the same db range
# if you let each image autoscale, the model just learns brightness
# instead of actual bat call structure, which is bad
GLOBAL_MIN_DB = -95.0
GLOBAL_MAX_DB = -35.0

WINDOW_SEC = 0.5   # 0.5 second windows, long enough to capture a pulse or two
NPERSEG = 1024     # stft window size, controls frequency resolution


def make_spectrogram(chunk, sr):
    # run the short-time fourier transform to get frequency content over time
    # freqs = frequency bins, times = time steps, Sxx = power at each freq/time
    freqs, times, Sxx = scipy.signal.spectrogram(chunk, fs=sr, nperseg=NPERSEG)

    # cut out everything outside the bat frequency range
    # we really don't need to look at anything below 18 khz or above 80 khz
    bat_range = (freqs >= FREQ_MIN) & (freqs <= FREQ_MAX)
    Sxx = Sxx[bat_range, :]

    # if no frequencies fell in the range somehow, just skip this chunk
    if Sxx.shape[0] == 0:
        return None

    # convert power to decibels, adding a tiny number to avoid log(0) which would crash
    Sxx_db = 10 * np.log10(Sxx + 1e-10)

    # clip to the global db range and normalize to 0-1
    # every single image uses the same min/max so they're all on the same scale
    Sxx_clipped = np.clip(Sxx_db, GLOBAL_MIN_DB, GLOBAL_MAX_DB)
    Sxx_norm = (Sxx_clipped - GLOBAL_MIN_DB) / (GLOBAL_MAX_DB - GLOBAL_MIN_DB)

    # flip vertically so high frequencies show up at the top of the image
    # just looks more natural and matches how spectrograms are usually displayed
    Sxx_norm = np.flipud(Sxx_norm)

    # convert to a grayscale png image and resize to 224x224
    # 224x224 is the standard input size for mobilenetv2
    img = Image.fromarray((Sxx_norm * 255).astype(np.uint8), mode='L')
    img = img.resize((224, 224), Image.LANCZOS)
    return img


def find_wav_files(folder):
    # walk the folder recursively so subfolders work fine
    # os.walk goes through every subdirectory automatically
    wav_files = []
    for root, dirs, files in os.walk(folder):
        for f in files:
            if f.lower().endswith('.wav'):
                wav_files.append(os.path.join(root, f))
    return wav_files


def process_folder(wav_folder, out_folder, label):
    # make sure the output folder exists before we try to save anything
    os.makedirs(out_folder, exist_ok=True)

    # grab all wav files in the folder
    wav_files = find_wav_files(wav_folder)
    if not wav_files:
        print(f"  no WAV files found in {wav_folder}")
        return 0

    print(f"  found {len(wav_files)} WAV files")
    total_saved = 0
    skipped = 0

    for i, wav_path in enumerate(wav_files):
        fname = os.path.basename(wav_path)

        # try to read the wav file, skip if it's corrupted or unreadable
        try:
            audio, sr = sf.read(wav_path)
        except Exception as e:
            print(f"  couldn't read {fname}: {e}")
            skipped += 1
            continue

        # audiomoth records stereo sometimes, just average to mono if so
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # need at least 36 khz sample rate to capture 18 khz frequencies
        # nyquist theorem says sample rate needs to be 2x the max frequency you want
        if sr < 36000:
            print(f"  skipping {fname}: sample rate {sr} Hz too low for bat frequencies")
            skipped += 1
            continue

        # how many samples fit in one 0.5 second window
        window_samples = int(WINDOW_SEC * sr)
        if window_samples == 0:
            continue

        # figure out how many complete windows we can get from this recording
        n_windows = len(audio) // window_samples
        file_saved = 0

        for w in range(n_windows):
            # slice out this 0.5 second window
            chunk = audio[w * window_samples : (w + 1) * window_samples]
            img = make_spectrogram(chunk, sr)

            # make_spectrogram returns None if the chunk had no usable frequencies
            if img is None:
                continue

            # build a unique output filename using the original wav name + window number
            # if the file is in a subfolder, add the subfolder name as a prefix
            # this prevents name collisions when multiple subfolders have files with the same name
            base = fname.rsplit('.', 1)[0]
            subfolder = os.path.basename(os.path.dirname(wav_path))
            if subfolder and subfolder != os.path.basename(wav_folder):
                prefix = subfolder[:12] + "_"
            else:
                prefix = ""
            out_name = f"{prefix}{base}_w{w:04d}.png"
            img.save(os.path.join(out_folder, out_name))
            file_saved += 1

        total_saved += file_saved

        # print a progress update every 50 files so we know it's still running
        if (i + 1) % 50 == 0 or (i + 1) == len(wav_files):
            print(f"  [{i+1}/{len(wav_files)}] processed... {total_saved} spectrograms so far")

    if skipped:
        print(f"  skipped {skipped} files (unreadable or wrong sample rate)")
    return total_saved


if __name__ == "__main__":
    # build paths relative to this script's location so it works on any machine
    base = os.path.dirname(__file__)

    # input folders from the dataset
    bat_wav_dir   = os.path.join(base, 'data', 'echolocation_calls')
    nobat_wav_dir = os.path.join(base, 'data', 'no_bat_noise')

    # output folders, one per class
    bat_out   = os.path.join(base, 'output', 'spectrograms', 'bat')
    nobat_out = os.path.join(base, 'output', 'spectrograms', 'nobat')

    # run both folders and print totals when done
    print("generating spectrograms from echolocation_calls (bat class)...")
    bat_count = process_folder(bat_wav_dir, bat_out, 'bat')

    print("\ngenerating spectrograms from no_bat_noise (nobat class)...")
    nobat_count = process_folder(nobat_wav_dir, nobat_out, 'nobat')

    print(f"\ndone! saved {bat_count} bat and {nobat_count} nobat spectrograms")
    print(f"total: {bat_count + nobat_count} images")

    # print reminder to run next file
    print("next: run train_cnn.py")