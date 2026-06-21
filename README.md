# 🏥 AI Patient Monitor

A real-time, webcam-based patient monitoring prototype that watches for signs of **pain, distress, and emergency hand gestures**, then raises visual and spoken alerts for caregivers. Built with OpenCV, MediaPipe, and an optional deep-learning facial-emotion classifier trained on FER2013.

> ⚠️ **Prototype / research project.** This is not a certified medical device and should not be used for real patient care. See [Limitations](#-known-limitations) before relying on it for anything beyond a demo.

## ✨ Features

- **Live emotion tracking** via webcam or video file, with two interchangeable detectors:
  - A fast **rule-based detector** using MediaPipe FaceMesh landmark geometry (no model download needed)
  - A **deep-learning detector** (EfficientNetB0, transfer-learned on FER2013) as a drop-in replacement
- **Hand-gesture recognition** (MediaPipe Hands) for `HELP`, `STOP`, `THUMBS_UP`, `OK`, and an emergency **fist-pump** pattern
- **Rule-based alert engine** that escalates `WARNING → CRITICAL` based on how long a patient shows pain/stress, with cooldowns to avoid alert spam
- **Spoken alerts** via `pyttsx3` (offline text-to-speech), with priority queuing and periodic repeats while a critical alert is active
- **On-screen HUD** — emotion, gesture, stress/pain timers, FPS, and alert banners overlaid on the video feed
- Session logging to `patient_monitor.log` and an in-app alert history (press `S` during a session)

## 🎬 How It Works

```
Webcam / video file
        │
        ▼
┌────────────────────┐     ┌────────────────────┐
│   EmotionDetector   │     │   GestureDetector   │
│  (FaceMesh rules     │     │  (MediaPipe Hands)  │
│   or EfficientNetB0) │     │                     │
└──────────┬──────────┘     └──────────┬──────────┘
           │  emotion                   │  gesture
           └────────────┬───────────────┘
                         ▼
               ┌──────────────────┐
               │   AlertSystem     │  tracks pain/stress duration,
               │                   │  fires WARNING / CRITICAL alerts
               └─────────┬─────────┘
                         ▼
        HUD overlay (cv2)  +  Spoken alert (pyttsx3)  +  Log file
```

1. Each frame is passed to the **emotion detector**, which classifies it into one of `neutral / happy / sad / angry / surprised / pain / stressed`, smoothed over a short rolling buffer to reduce flicker.
2. The same frame is passed to the **gesture detector**, which looks at hand-landmark geometry to recognize `HELP`, `STOP`, `THUMBS_UP`, `OK`, or a repeated fist-pump treated as `EMERGENCY`.
3. The **alert system** tracks how long a patient has been in pain or visible distress. Crossing a configurable time threshold (or any emergency gesture) fires a `WARNING` or `CRITICAL` alert, shown on-screen and spoken aloud, with cooldowns and periodic repeats while critical.
4. A **thumbs-up** gesture from the patient clears any active alert.

## 📁 Project Structure

```
patient_ai_project/
├── patient_monitor/              # Main application
│   ├── main.py                   # Entry point — video loop, HUD, key controls
│   ├── emotion_detector.py       # Rule-based emotion detector (MediaPipe FaceMesh)
│   ├── emotion_detector_dl.py    # Deep-learning emotion detector (EfficientNetB0)
│   ├── gesture_detector.py       # Hand-gesture recognizer (MediaPipe Hands)
│   ├── alert_system.py           # Alert escalation + offline voice alerts (pyttsx3)
│   ├── fer_efficientnetb0_final.h5
│   ├── label_map.json            # FER2013 class index → label
│   └── *_old.py                  # Earlier iterations, kept for reference
├── models/                       # Trained model artifacts (mirrors patient_monitor/)
│   ├── fer_efficientnetb0_final.keras / .h5
│   ├── fer_phase1_best.keras     # Best checkpoint, head-only training
│   ├── fer_phase2_best.keras     # Best checkpoint, fine-tuning phase
│   └── label_map.json
├── training/
│   ├── fer2013_transfer_learning.ipynb   # Full training notebook
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── per_class_accuracy.png
│   ├── class_distribution.png
│   └── sample_images.png / sample_predictions.png
└── dataset_link.txt               # FER2013 dataset source (Kaggle)
```

## 🚀 Getting Started

### Prerequisites

- Python 3.11
- A webcam (or a video file to use as input)
- Windows is the tested platform for voice alerts (`pyttsx3` uses SAPI5); Linux/macOS work for detection but may need a different TTS backend

### Installation

```bash
git clone <your-repo-url>
cd patient_ai_project/patient_monitor
pip install -r requirements.txt
```

This project doesn't ship a `requirements.txt` yet — create one with at least:

```
opencv-python
mediapipe
numpy
tensorflow          # only needed for the deep-learning emotion detector
pyttsx3              # offline text-to-speech for spoken alerts
```

### Run it

```bash
# Default webcam
python main.py

# A specific webcam index
python main.py --camera 1

# A video file instead of a live camera
python main.py --source path/to/video.mp4
```

**Controls while running:**

| Key | Action |
|-----|--------|
| `Q` / `Esc` | Quit |
| `R` | Manually reset/clear the active alert |
| `S` | Print alert history to the console |

### Configuration

The app reads settings from environment variables (see `build_config()` in `main.py`):

| Variable | Default | Description |
|---|---|---|
| `STRESS_SEC` | `8` | Seconds of continuous stress/distress before a `WARNING` |
| `PAIN_SEC` | `5` | Seconds of continuous pain before a `CRITICAL` alert |
| `COOLDOWN` | `30` | Seconds between repeated alerts of the same kind |
| `PATIENT_ID` | `P-001` | Shown on the HUD and in spoken alerts |
| `PATIENT_NAME` | `Patient` | Used in spoken alert messages |
| `ROOM` | `Room 101` | Used in spoken alert messages |
| `VOICE_ENABLED` | `1` | Set to `0`/`false` to disable spoken alerts |
| `VOICE_RATE` | `148` | Speech rate (words/min) |
| `VOICE_VOLUME` | `1.0` | Speech volume, `0.0`–`1.0` |
| `VOICE_REPEAT` | `15` | Seconds between repeated voice alerts while CRITICAL |

To switch from the rule-based emotion detector to the deep-learning one, change the import in `main.py`:

```python
# from emotion_detector import EmotionDetector
from emotion_detector_dl import EmotionDetector
```

## 🧠 The Emotion Model

The deep-learning detector fine-tunes **EfficientNetB0** (ImageNet weights) on **[FER2013](https://www.kaggle.com/datasets/msambare/fer2013)** in two phases, documented end-to-end in `training/fer2013_transfer_learning.ipynb`:

1. **Phase 1 (head-only):** backbone frozen, a new `GlobalAvgPool → BN → Dropout → Dense(256) → BN → Dropout → Dense(7, softmax)` head trained for up to 10 epochs.
2. **Phase 2 (fine-tuning):** the top backbone layers are unfrozen and trained for up to 20 more epochs at a 100× lower learning rate.

Class imbalance (FER2013's `disgust` class is tiny) is handled with computed class weights and augmentation (rotation, shift, zoom, flip, brightness jitter).

The 7 raw FER2013 classes are remapped to the app's patient-monitoring vocabulary:

| FER2013 class | Mapped to |
|---|---|
| `angry` | `angry` |
| `disgust`, `fear` | `stressed` |
| `happy` | `happy` |
| `neutral` | `neutral` |
| `sad` | `sad` |
| `surprise` | `surprised` |

> Note: FER2013 has no `pain` label. The rule-based detector estimates pain from brow-furrow + mouth-openness geometry; the deep-learning detector currently has **no dedicated pain class** and will report a nearby emotion (e.g. `stressed` or `angry`) instead.

### Training results

![Training curves](training/training_curves.png)

| Metric | Value |
|---|---|
| Test accuracy | **23.5%** |
| Test top-2 accuracy | 42.6% |
| Test loss | 1.88 |

![Confusion matrix](training/confusion_matrix.png)

## ⚠️ Known Limitations

Being upfront about this matters more in a patient-monitoring context than almost anywhere else:

- **The deep-learning emotion model performs poorly** — 23.5% test accuracy on 7 classes (chance level ≈ 14%), and the validation curves show it struggling to generalize. The **rule-based detector is currently the more dependable default** despite being a simpler heuristic.
- **No `pain` class exists in the training data.** Pain detection is either a hand-tuned geometric heuristic (rule-based detector) or inferred indirectly through related emotions (deep-learning detector) — neither is clinically validated.
- **Single-face, single-hand assumption.** The detectors are built around `max_num_faces=1` / `max_num_hands=1` and won't track multiple people or hands in frame.
- **FER2013 is a posed/in-the-wild dataset of generic facial expressions**, not patient-specific or clinically labeled pain/distress data — a domain gap that likely explains some of the low accuracy.
- **No real patient validation.** This has not been tested against real clinical pain/distress signals or compared to a clinical pain scale.
- Voice alerts depend on `pyttsx3` + the OS speech engine (SAPI5 on Windows); behavior may vary or require setup on other platforms.

## 🗺️ Possible Next Steps

- Collect or source a dataset with genuine pain/distress labels (e.g. clinical pain-expression datasets) rather than relying on FER2013 alone
- Add a held-out calibration step per patient, since baseline facial expressiveness varies a lot between individuals
- Multi-person/multi-hand support for shared rooms or multiple patients in frame
- Replace environment-variable configuration with a config file or simple settings UI
- Package the email/webhook alert routing from `alert_system_old.py` into the current `AlertSystem` if remote notifications are needed

## 📦 Dataset

Facial emotion data: [FER2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013?select=test) (see `dataset_link.txt`).

