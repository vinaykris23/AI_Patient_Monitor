"""
gesture_detector.py
Recognises emergency hand gestures via MediaPipe Hands:
  • HELP        – open palm, all fingers extended & spread
  • STOP        – open palm, fingers together, facing camera
  • THUMBS_UP   – thumb up, other fingers curled
  • OK          – thumb + index tip pinch, others extended
  • EMERGENCY   – fist pumped 3× within 2 s (repeated fist)
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import mediapipe as mp
import numpy as np


# ─── Landmark indices ────────────────────────────────────────────────────────
WRIST        = 0
THUMB_CMC    = 1; THUMB_MCP = 2;  THUMB_IP  = 3;  THUMB_TIP  = 4
INDEX_MCP    = 5; INDEX_PIP = 6;  INDEX_DIP = 7;  INDEX_TIP  = 8
MIDDLE_MCP   = 9; MIDDLE_PIP= 10; MIDDLE_DIP= 11; MIDDLE_TIP = 12
RING_MCP     = 13;RING_PIP  = 14; RING_DIP  = 15; RING_TIP   = 16
PINKY_MCP    = 17;PINKY_PIP = 18; PINKY_DIP = 19; PINKY_TIP  = 20

TIPS   = [THUMB_TIP,  INDEX_TIP,  MIDDLE_TIP,  RING_TIP,  PINKY_TIP]
PIPS   = [THUMB_IP,   INDEX_PIP,  MIDDLE_PIP,  RING_PIP,  PINKY_PIP]
MCPS   = [THUMB_MCP,  INDEX_MCP,  MIDDLE_MCP,  RING_MCP,  PINKY_MCP]


@dataclass
class GestureResult:
    gesture: str               # e.g. "HELP", "NONE"
    confidence: float          # 0–1
    is_emergency: bool
    timestamp: float = field(default_factory=time.time)


class GestureDetector:
    """
    Detects emergency hand gestures for a patient-monitoring system.
    """

    EMERGENCY_GESTURES = {"HELP", "STOP", "EMERGENCY"}
    FIST_WINDOW        = 2.0   # seconds
    FIST_THRESHOLD     = 3     # pumps to trigger EMERGENCY

    def __init__(self):
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self._fist_times: deque = deque()
        self._prev_was_fist = False
        self._buffer: deque = deque(maxlen=6)
        self.last_result: Optional[GestureResult] = None

    # ── public ───────────────────────────────────────────────────────────────

    def process_frame(self, bgr_frame) -> Optional[GestureResult]:
        import cv2
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        if not results.multi_hand_landmarks:
            self._buffer.append("NONE")
            self._prev_was_fist = False
            result = GestureResult("NONE", 0.0, False)
            self.last_result = result
            return result

        lm_list = results.multi_hand_landmarks[0].landmark
        pts = np.array([[l.x, l.y, l.z] for l in lm_list])

        gesture, conf = self._classify(pts)

        # ── fist-pump / emergency detection ──
        is_fist = gesture == "_FIST"
        if is_fist and not self._prev_was_fist:
            self._fist_times.append(time.time())
        self._prev_was_fist = is_fist

        # purge old fist events
        cutoff = time.time() - self.FIST_WINDOW
        while self._fist_times and self._fist_times[0] < cutoff:
            self._fist_times.popleft()

        if len(self._fist_times) >= self.FIST_THRESHOLD:
            gesture = "EMERGENCY"
            conf    = 0.95
            self._fist_times.clear()

        if gesture == "_FIST":
            gesture = "NONE"   # raw fist alone is not a gesture

        self._buffer.append(gesture)
        smoothed = self._smooth()

        result = GestureResult(
            gesture      = smoothed,
            confidence   = conf,
            is_emergency = smoothed in self.EMERGENCY_GESTURES,
        )
        self.last_result = result
        return result

    def draw_overlay(self, frame, result: GestureResult):
        import cv2
        colour = (0, 60, 255) if result.is_emergency else (60, 200, 60)
        label = f"Gesture: {result.gesture}  ({result.confidence:.0%})"
        cv2.putText(frame, label, (10, 70),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, colour, 2)
        if result.is_emergency:
            # flashing red border
            t = int(time.time() * 4) % 2
            if t:
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)

    def release(self):
        self._hands.close()

    # ── internals ────────────────────────────────────────────────────────────

    def _tip_extended(self, pts, finger_idx: int) -> bool:
        """True if a non-thumb finger tip is above its PIP (extended)."""
        tip = TIPS[finger_idx]
        pip = PIPS[finger_idx]
        return pts[tip][1] < pts[pip][1]  # lower y = higher on screen

    def _thumb_extended(self, pts) -> bool:
        return pts[THUMB_TIP][0] < pts[THUMB_IP][0]   # left hand heuristic

    def _fingers_extended(self, pts):
        """Returns list[bool] for [thumb, index, middle, ring, pinky]."""
        ext = [self._thumb_extended(pts)]
        for i in range(1, 5):
            ext.append(self._tip_extended(pts, i))
        return ext

    def _all_curled(self, pts) -> bool:
        return not any(self._fingers_extended(pts)[1:])

    def _spread(self, pts) -> float:
        """Average fingertip spread (std of x coords of tips 1-4)."""
        xs = [pts[TIPS[i]][0] for i in range(1, 5)]
        return float(np.std(xs))

    def _pinch_dist(self, pts) -> float:
        return float(np.linalg.norm(pts[THUMB_TIP][:2] - pts[INDEX_TIP][:2]))

    def _classify(self, pts):
        ext = self._fingers_extended(pts)
        thumb, index, middle, ring, pinky = ext
        all_ext   = all(ext)
        four_ext  = all(ext[1:])    # index–pinky up
        spread    = self._spread(pts)
        pinch     = self._pinch_dist(pts)
        hand_size = float(np.linalg.norm(pts[WRIST][:2] - pts[MIDDLE_MCP][:2])) or 0.01

        # HELP – all 5 fingers extended AND spread out
        if all_ext and spread > 0.08:
            return "HELP", 0.90

        # STOP – 4 fingers extended, together (low spread), thumb may be in
        if four_ext and spread < 0.07:
            return "STOP", 0.88

        # THUMBS_UP – thumb up, rest curled
        if thumb and not any(ext[1:]):
            return "THUMBS_UP", 0.90

        # OK – thumb + index pinch, middle/ring/pinky extended
        if pinch / hand_size < 0.25 and middle and ring and pinky:
            return "OK", 0.85

        # raw FIST (used for pump detection)
        if self._all_curled(pts) and not thumb:
            return "_FIST", 0.80

        return "NONE", 0.50

    def _smooth(self) -> str:
        from collections import Counter
        counts = Counter(self._buffer)
        return counts.most_common(1)[0][0]
