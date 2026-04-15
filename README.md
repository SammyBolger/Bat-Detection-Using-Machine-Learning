# Bat Detection Using Machine Learning
**Independent Study — Data Science & Machine Learning**
Concordia College, Moorhead, Minnesota — Spring 2026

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

---

## Full Dataset & Trained Model

The complete project — including all 33,167 labeled recordings, generated
spectrograms, trained model weights, and output plots — is available here:

📦 **[Download Full Project (Google Drive)](YOUR_LINK_HERE)**

The dataset contains:
- 12,985 confirmed bat echolocation recordings (`echolocation_calls/`)
- 20,182 confirmed no-bat recordings (`no_bat_noise/`)
- All spectrograms and diagnostic plots generated from training

---

## This Repository

This repo contains the full source code and 3 sample recordings to demonstrate
the pipeline. To run on the full dataset, download it from the link above and
place the folders as described below.

### Folder Structure
