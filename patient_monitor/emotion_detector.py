
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
import cv2
import mediapipe as mp
import numpy as np


# ─── Landmark indices) ────────────────────────────
_MOUTH_LEFT   = 61
_MOUTH_RIGHT  = 291
_UPPER_LIP    = 13
_LOWER_LIP    = 14
_LEFT_BROW_IN = 107
_LEFT_BROW_OUT= 105
_RIGHT_BROW_IN= 336
_RIGHT_BROW_OUT= 334
_LEFT_EYE_TOP = 159
_LEFT_EYE_BOT = 145
_RIGHT_EYE_TOP= 386
_RIGHT_EYE_BOT= 374
_NOSE_TIP     = 4
_CHIN         = 152
_FOREHEAD     = 10

PAIN_STRESS_EMOTIONS = {"pain", "stressed", "angry", "sad"}


@dataclass
class EmotionResult:
    emotion: str
    confidence: float         
    scores: dict              
    timestamp: float = field(default_factory=time.time)


class EmotionDetector:
    
    def __init__(self, buffer_len: int = 10):
        self._mp_face = mp.solutions.face_mesh
        self._face_mesh = self._mp_face.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._buffer: deque = deque(maxlen=buffer_len)
        self.last_result: Optional[EmotionResult] = None

    # ── public ───────────────────────────────────────────────────────────────

    def process_frame(self, bgr_frame) -> Optional[EmotionResult]:

        
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        lm = results.multi_face_landmarks[0].landmark
        h, w = bgr_frame.shape[:2]
        pts = np.array([[l.x * w, l.y * h] for l in lm])

        scores = self._compute_scores(pts, w, h)
        emotion, conf = self._classify(scores)

        self._buffer.append(emotion)
        smoothed = self._smooth()

        result = EmotionResult(emotion=smoothed, confidence=conf, scores=scores)
        self.last_result = result
        return result

    def draw_overlay(self, frame, result: EmotionResult):
    
        import cv2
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
        self._face_mesh.close()

    # ── internals ──

    def _pt(self, pts, idx):
        return pts[idx]

    def _dist(self, pts, a, b):
        return float(np.linalg.norm(pts[a] - pts[b]))

    def _compute_scores(self, pts, w, h) -> dict:
        face_h = self._dist(pts, _FOREHEAD, _CHIN) or 1

        # --- mouth openness (vertical / horizontal ratio) ---
        mouth_open  = self._dist(pts, _UPPER_LIP, _LOWER_LIP) / face_h
        mouth_width = self._dist(pts, _MOUTH_LEFT, _MOUTH_RIGHT) / face_h

        # --- eye openness ---
        leye = self._dist(pts, _LEFT_EYE_TOP,  _LEFT_EYE_BOT)  / face_h
        reye = self._dist(pts, _RIGHT_EYE_TOP, _RIGHT_EYE_BOT) / face_h
        eye_open = (leye + reye) / 2

        # --- brow raise (brow-y vs eye-y, negative = raised) ---
        brow_left_y  = (pts[_LEFT_BROW_IN][1]  + pts[_LEFT_BROW_OUT][1])  / 2
        brow_right_y = (pts[_RIGHT_BROW_IN][1] + pts[_RIGHT_BROW_OUT][1]) / 2
        eye_left_y   = (pts[_LEFT_EYE_TOP][1]  + pts[_LEFT_EYE_BOT][1])   / 2
        eye_right_y  = (pts[_RIGHT_EYE_TOP][1] + pts[_RIGHT_EYE_BOT][1])  / 2

        brow_raise = (
            (eye_left_y  - brow_left_y) +
            (eye_right_y - brow_right_y)
        ) / 2 / face_h   # positive = brows raised

        # --- brow furrow (inner brow distance narrowing) ---
        brow_inner_dist = self._dist(pts, _LEFT_BROW_IN, _RIGHT_BROW_IN) / face_h
        # baseline ≈ 0.18 – 0.22; smaller → furrow
        brow_furrow = max(0.0, 0.20 - brow_inner_dist) * 10   # 0-1 range

        # --- mouth corner direction (up = happy, down = sad) ---
        corner_left_y  = pts[_MOUTH_LEFT][1]
        corner_right_y = pts[_MOUTH_RIGHT][1]
        upper_lip_y    = pts[_UPPER_LIP][1]
        avg_corner_y   = (corner_left_y + corner_right_y) / 2
        smile_score    = (upper_lip_y - avg_corner_y) / face_h   # +ve = smile

        # ── rule-based score mapping ──────────────────────────────────────
        scores = {
            "neutral":   0.3,
            "happy":     float(np.clip(smile_score * 8,       0, 1)),
            "sad":       float(np.clip(-smile_score * 6,      0, 1)),
            "angry":     float(np.clip(brow_furrow - 0.1,     0, 1)),
            "surprised": float(np.clip(brow_raise * 5 + mouth_open * 8 - 0.5, 0, 1)),
            "pain":      float(np.clip(brow_furrow * 0.6 + mouth_open * 4 - 0.3, 0, 1)),
            "stressed":  float(np.clip(brow_furrow * 0.8 + (-smile_score) * 3, 0, 1)),
        }
        return scores

    def _classify(self, scores: dict):
        best = max(scores, key=scores.get)
        total = sum(scores.values()) or 1
        conf  = scores[best] / total
        return best, conf

    def _smooth(self) -> str:
        from collections import Counter
        counts = Counter(self._buffer)
        return counts.most_common(1)[0][0]
