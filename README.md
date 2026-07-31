# Bat Detection Using Machine Learning
**Independent Study — Data Science & Machine Learning**
Concordia College, Moorhead, Minnesota — Spring 2026

**Live demo:** _[add Hugging Face Space link here once deployed]_

Automated bat echolocation call detection from AudioMoth ultrasonic recordings.
Converts raw WAV files into spectrogram images, then trains a MobileNetV2 CNN
(transfer learning) to classify bat calls vs. background noise.

**Final validation accuracy: 96.4%**

---

## Results

| Metric | Value |
|---|---|
| Overall accuracy | 96.4% |
| Bat recall | 94.6% |
| No-bat recall | 97.5% |
| Test set size | 6,634 images |
| Training set size | ~26,500 images |

![Confusion matrix](samples/confusion_matrix.png)
![Training curves](samples/training_curves.png)

---

## Data

This repo ships with a small set of examples so the demo (`app.py`) works out
of the box without needing the full dataset:

- **Samples in this repo** (`samples/`): 3 bat-call and 3 no-bat WAV clips,
  2 example spectrograms per class, and the plots above.
- **Full dataset** (33,167 labeled recordings): see
  [Full Dataset & Trained Model](#full-dataset--trained-model) below.
- **Trained weights**: bundled directly in this repo at
  `models/bat_model.keras` (~11MB) — no separate download needed.

### Example spectrograms

| Bat call | Bat call | No-bat noise | No-bat noise |
|---|---|---|---|
| ![](samples/20250801_212000T__0ms_w0000.png) | ![](samples/20250801_212000T__1200ms_w0000.png) | ![](samples/20250801_203000T__0ms_w0000.png) | ![](samples/20250801_203000T__1200ms_w0000.png) |

---

## Full Dataset & Trained Model

The complete project — including all 33,167 labeled recordings, generated
spectrograms, trained model weights, and output plots is available here, 
whats in this repo is a demo due to the size of all the audio recordings I
wasn't able to upload to GitHub:

**[Download Full Project (Google Drive)](https://drive.google.com/drive/folders/1fUDPfLllTGbqvu0wnWsJlsez6MTM66gP?usp=sharing)**

The dataset contains:
- 12,985 confirmed bat echolocation recordings (`echolocation_calls/`)
- 20,182 confirmed no-bat recordings (`no_bat_noise/`)
- All spectrograms and diagnostic plots generated from training

---

## How to Run

### 1. Install dependencies
pip install -r requirements.txt
- Installs libraries

### 2. Add your data
Place .WAV recordings into the appropriate folders:
- Bat recordings → `data/echolocation_calls/`
- No-bat recordings → `data/no_bat_noise/`

### 3. Generate spectrograms
python make_spectrograms.py
- Outputs 224×224 grayscale PNG spectrograms to `output/spectrograms/`.

### 4. Train the model
python train_cnn.py
- Outputs 5 diagnostic plots to `output/plots/` and saves the best model to `models/bat_model.keras`.

---

## How It Works

**Step 1 — Chunking:** Each 20-second WAV is sliced into 0.5-second windows.

**Step 2 — Spectrograms:** Each chunk is converted to a 2D image via STFT.
Only the 18–80 kHz band is kept (bat call range). Amplitude is converted to
decibels and globally normalized to a fixed range so all images are comparable.

**Step 3 — Transfer Learning:** MobileNetV2 (pretrained on ImageNet by Google,
Sandler et al. 2018) is used as a frozen feature extractor. A small
classification head is trained on top to recognize bat call patterns.

**Step 4 — Evaluation:** The model is tested on a 80%/20% split.
Output includes a confusion matrix and more.

---

## Known Limitations

**Train/val split leakage:** the current 80/20 split (`train_cnn.py`,
`load_data()`) shuffles and splits at the individual spectrogram-image level,
with no grouping by source recording. Since many WAV files (and their 0.5s
spectrogram chunks) come from the same overnight recording session, it's
likely some chunks from the same session land in both train and val, which
can inflate validation accuracy. A `GroupShuffleSplit` keyed on recording
session would fix this — not yet applied.

---
