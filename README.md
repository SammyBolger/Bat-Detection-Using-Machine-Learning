# Bat Echolocation Detection

**Concordia Bat Project, Independent Study, Spring 2026**
Concordia College, Moorhead, MN

Automated bat echolocation call detection from AudioMoth ultrasonic recordings. Converts raw 384 kHz WAV files into spectrogram images, then trains a MobileNetV2 CNN via transfer learning to classify bat calls vs. background noise.

**Final validation accuracy: 96.4%** on a held-out set of 6,634 spectrograms.

- [Technical Report (PDF)](docs/BatNoBatTechnicalReport.pdf)
- [Download BatFieldTools desktop app for macOS](../../releases/latest)

---

## Results

| Metric | Value |
|---|---|
| Overall accuracy | 96.4% |
| Bat recall | 94.6% |
| No-bat recall | 97.5% |
| Test set size | 6,634 spectrograms |
| Training set size | ~26,500 spectrograms |
| Base architecture | MobileNetV2 (ImageNet pretrained) |

![Confusion matrix](samples/confusion_matrix.png)
![Training curves](samples/training_curves.png)

---

## What's in this repo

| Path | Purpose |
|---|---|
| `make_spectrograms.py` | Chunks WAVs into 0.5s windows and converts each to a 224x224 spectrogram |
| `train_cnn.py` | Trains the MobileNetV2 classification head, saves best weights to `models/` |
| `streamlit_app.py` | Local demo that classifies uploaded WAV files |
| `models/bat_model.keras` | Trained weights (~11 MB) |
| `samples/` | 3 bat and 3 no-bat WAVs, example spectrograms, confusion matrix, training curves |
| `docs/` | Technical report and BatFieldTools install guide |
| `tests/` | Regression tests for the preprocessing pipeline |

### Example spectrograms

| Bat call | Bat call | No-bat noise | No-bat noise |
|---|---|---|---|
| ![](samples/20250801_212000T__0ms_w0000.png) | ![](samples/20250801_212000T__1200ms_w0000.png) | ![](samples/20250801_203000T__0ms_w0000.png) | ![](samples/20250801_203000T__1200ms_w0000.png) |

---

## Data

The full dataset (33,167 labeled recordings) is too large for GitHub. This repo ships with a small `samples/` folder so the demo runs out of the box.

**[Download the full dataset (Google Drive)](https://drive.google.com/drive/folders/1fUDPfLllTGbqvu0wnWsJlsez6MTM66gP?usp=sharing)**

- 12,985 confirmed bat echolocation recordings (`echolocation_calls/`)
- 20,182 confirmed no-bat recordings (`no_bat_noise/`)
- All generated spectrograms and diagnostic plots

---

## BatFieldTools (macOS desktop app)

BatFieldTools is a standalone macOS app that runs the trained model on WAV recordings without requiring Python or the training pipeline. It bundles three tools:

- **BatCompressor** trims and compresses AudioMoth recordings for transport
- **BatInspector** visualizes spectrograms of individual recordings
- **BatNoBat** batch-classifies recordings using the trained model

**[Download BatFieldTools-macOS.zip from Releases](../../releases/latest)**

Install: unzip, drag `BatFieldTools/` into `/Applications`, then double-click `BatFieldLauncher`. Full step-by-step guide in [docs/BatFieldTools_InstallGuide.pdf](docs/BatFieldTools_InstallGuide.pdf).

---

## Running the training pipeline locally

### 1. Install dependencies
```
pip install -r requirements.txt
```

### 2. Add your data
Place `.WAV` recordings into:
- Bat recordings: `data/echolocation_calls/`
- No-bat recordings: `data/no_bat_noise/`

### 3. Generate spectrograms
```
python make_spectrograms.py
```
Outputs 224x224 grayscale PNG spectrograms to `output/spectrograms/`.

### 4. Train the model
```
python train_cnn.py
```
Outputs 5 diagnostic plots to `output/plots/` and saves the best weights to `models/bat_model.keras`.

### 5. (Optional) Run the local demo
```
streamlit run streamlit_app.py
```

---

## How it works

1. **Chunking.** Each 20-second WAV is sliced into 0.5-second windows.
2. **Spectrograms.** Each chunk is converted to a 2D image via STFT. Only the 18-80 kHz band is kept (bat call range). Amplitude is converted to decibels and globally normalized so all images are comparable.
3. **Transfer learning.** MobileNetV2 (pretrained on ImageNet, Sandler et al. 2018) is used as a frozen feature extractor. A small classification head is trained on top to recognize bat call patterns.
4. **Evaluation.** 80/20 train/val split. Output includes a confusion matrix and diagnostic plots.

Full methodology, Alpha and Beta model iterations, and calibration details are in the [technical report](docs/BatNoBatTechnicalReport.pdf).

---

## Known limitations

**Train/val split leakage.** The current 80/20 split (`train_cnn.py`, `load_data()`) shuffles and splits at the individual spectrogram-image level, with no grouping by source recording. Since many WAV files (and their 0.5s spectrogram chunks) come from the same overnight recording session, some chunks from the same session likely land in both train and val, which can inflate validation accuracy. A `GroupShuffleSplit` keyed on recording session would fix this. Not yet applied.

---

## Acknowledgments

Independent study conducted with Dr. Darin J. Ulness (Department of Chemistry, Concordia College). The trained model and BatFieldTools desktop app are used operationally by the Concordia Bat Project.
