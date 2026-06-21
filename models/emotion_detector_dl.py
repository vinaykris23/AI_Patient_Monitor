import json
import time
from collections import deque, Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

PAIN_STRESS_EMOTIONS = {"pain", "stressed", "angry", "sad"}
MODEL_DIR = Path(__file__).parent


@dataclass
class EmotionResult:
    emotion: str
    confidence: float
    scores: dict
    timestamp: float = field(default_factory=time.time)


class EmotionDetector:
    """
    Deep-learning emotion detector.
    Uses MediaPipe Face Detection to crop the face region,
    then passes it to the trained EfficientNetB0 classifier.
    """

    # FER2013 classes that roughly map to patient-relevant categories.
    # The model outputs FER2013 class names; we remap a few for the alert system.
    REMAP = {
        "angry":    "angry",
        "disgust":  "stressed",
        "fear":     "stressed",
        "happy":    "happy",
        "neutral":  "neutral",
        "sad":      "sad",
        "surprise": "surprised",
    }

    def __init__(self,
                 model_path: str  = None,
                 labels_path: str = None,
                 img_size: tuple  = (96, 96),
                 buffer_len: int  = 10):

        model_path  = model_path  or str(MODEL_DIR / "fer_efficientnetb0_final.h5")
        labels_path = labels_path or str(MODEL_DIR / "label_map.json")

        self._model    = tf.keras.models.load_model(model_path, compile=False)
        self._img_size = img_size

        with open(labels_path) as f:
            self._labels = json.load(f)   # {"0": "angry", ...}

        # MediaPipe face detector for bounding-box crop
        self._mp_fd = mp.solutions.face_detection
        self._fd    = self._mp_fd.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )

        self._buffer: deque = deque(maxlen=buffer_len)
        self.last_result: Optional[EmotionResult] = None

    def process_frame(self, bgr_frame) -> Optional[EmotionResult]:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        fd_results = self._fd.process(rgb)

        if not fd_results.detections:
            return None

        # Use the highest-confidence detection
        det = max(fd_results.detections, key=lambda d: d.score[0])
        bb  = det.location_data.relative_bounding_box
        h, w = bgr_frame.shape[:2]

        x1 = max(0, int(bb.xmin * w))
        y1 = max(0, int(bb.ymin * h))
        x2 = min(w, int((bb.xmin + bb.width)  * w))
        y2 = min(h, int((bb.ymin + bb.height) * h))

        face = rgb[y1:y2, x1:x2]
        if face.size == 0:
            return None

        face_resized = cv2.resize(face, self._img_size) / 255.0
        inp  = np.expand_dims(face_resized, 0).astype(np.float32)
        probs = self._model.predict(inp, verbose=0)[0]

        raw_scores = {self._labels[str(i)]: float(probs[i]) for i in range(len(probs))}
        raw_class  = max(raw_scores, key=raw_scores.get)
        mapped     = self.REMAP.get(raw_class, raw_class)
        conf       = raw_scores[raw_class]

        self._buffer.append(mapped)
        smoothed = Counter(self._buffer).most_common(1)[0][0]

        result = EmotionResult(emotion=smoothed, confidence=conf, scores=raw_scores)
        self.last_result = result
        return result

    def draw_overlay(self, frame, result: EmotionResult):
        colour = {
            "neutral":   (180, 180, 180),
            "happy":     (50,  220,  50),
            "sad":       (255, 140,   0),
            "angry":     (0,    50, 255),
            "surprised": (0,   220, 255),
            "pain":      (0,     0, 200),
            "stressed":  (0,   100, 255),
        }.get(result.emotion, (200, 200, 200))
        label = f"Emotion: {result.emotion.upper()}  ({result.confidence:.0%})"
        cv2.putText(frame, label, (10, 35),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, colour, 2)

    def release(self):
        self._fd.close()
