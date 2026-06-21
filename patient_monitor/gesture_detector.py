import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


# ─── Landmark indices (MediaPipe 21-point hand model) ────────────────────────
WRIST       = 0
THUMB_CMC   = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
INDEX_MCP   = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
MIDDLE_MCP  = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
RING_MCP    = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
PINKY_MCP   = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20

TIPS  = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
PIPS  = [THUMB_IP,  INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]
MCPS  = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]

INFERENCE_SIZE = (320, 240)   
SKIP_FRAMES    = 2            


@dataclass
class GestureResult:
    gesture:      str
    confidence:   float
    is_emergency: bool
    timestamp:    float = field(default_factory=time.time)


class GestureDetector:

    EMERGENCY_GESTURES = {"HELP", "STOP", "EMERGENCY"}
    FIST_WINDOW        = 2.5   # seconds – window for counting fist pumps
    FIST_THRESHOLD     = 3     # number of pumps to fire EMERGENCY

    def __init__(self,
                 skip_frames:   int   = SKIP_FRAMES,
                 buffer_len:    int   = 3,
                 infer_size:    tuple = INFERENCE_SIZE):

        self._skip      = max(1, skip_frames)
        self._infer_w, self._infer_h = infer_size
        self._frame_idx = 0

        self._mp_hands = mp.solutions.hands
        self._hands    = self._mp_hands.Hands(
            static_image_mode        = False,
            max_num_hands            = 1,
            model_complexity         = 0,       # 0 = lite/fast, 1 = full
            min_detection_confidence = 0.55,
            min_tracking_confidence  = 0.55,
        )

        self._fist_times:    deque = deque()
        self._prev_was_fist: bool  = False
        self._buffer:        deque = deque(maxlen=buffer_len)
        self._cached:  Optional[GestureResult] = None
        self.last_result: Optional[GestureResult] = None

    

    def process_frame(self, bgr_frame) -> GestureResult:
        self._frame_idx += 1

        # Return cached result on skipped frames (keeps video loop fast)
        if self._frame_idx % self._skip != 0 and self._cached is not None:
            return self._cached

        # Downscale for faster inference
        small = cv2.resize(bgr_frame, (self._infer_w, self._infer_h))
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_result = self._hands.process(rgb)

        if not mp_result.multi_hand_landmarks:
            self._prev_was_fist = False
            self._buffer.append("NONE")
            result = GestureResult("NONE", 0.0, False)
            self._cached = result
            self.last_result = result
            return result

        lm   = mp_result.multi_hand_landmarks[0].landmark
        pts  = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)

        # Determine handedness for correct thumb logic
        handed = "Right"
        if mp_result.multi_handedness:
            handed = mp_result.multi_handedness[0].classification[0].label

        raw_gesture, conf = self._classify(pts, handed)

        # Fist-pump counter for EMERGENCY
        is_fist = raw_gesture == "_FIST"
        if is_fist and not self._prev_was_fist:
            self._fist_times.append(time.time())
        self._prev_was_fist = is_fist

        now    = time.time()
        cutoff = now - self.FIST_WINDOW
        while self._fist_times and self._fist_times[0] < cutoff:
            self._fist_times.popleft()

        if len(self._fist_times) >= self.FIST_THRESHOLD:
            raw_gesture = "EMERGENCY"
            conf        = 0.97
            self._fist_times.clear()
        elif raw_gesture == "_FIST":
            raw_gesture = "NONE"

        self._buffer.append(raw_gesture)
        smoothed = Counter(self._buffer).most_common(1)[0][0]

        result = GestureResult(
            gesture      = smoothed,
            confidence   = conf,
            is_emergency = smoothed in self.EMERGENCY_GESTURES,
        )
        self._cached     = result
        self.last_result = result
        return result

    def release(self):
        self._hands.close()

    

    def _dist(self, pts, a: int, b: int) -> float:
        return float(np.linalg.norm(pts[a, :2] - pts[b, :2]))

    def _finger_extended(self, pts, finger: int) -> Tuple[bool, float]:
        tip = TIPS[finger]
        pip = PIPS[finger]
        mcp = MCPS[finger]
        d_tip = self._dist(pts, tip, mcp)
        d_pip = self._dist(pts, pip, mcp)
        ratio = d_tip / (d_pip + 1e-6)
        return ratio > 1.15, ratio          # 1.15 = 15% farther than PIP

    def _thumb_extended(self, pts, handed: str) -> Tuple[bool, float]:
        d_tip  = self._dist(pts, THUMB_TIP,  INDEX_MCP)
        d_base = self._dist(pts, THUMB_CMC,  INDEX_MCP)
        ratio  = d_tip / (d_base + 1e-6)
        return ratio > 1.3, ratio

    def _all_fingers_status(self, pts, handed: str):
        t_ext, t_r = self._thumb_extended(pts, handed)
        exts  = [t_ext]
        ratios = [t_r]
        for i in range(1, 5):
            e, r = self._finger_extended(pts, i)
            exts.append(e)
            ratios.append(r)
        return exts, ratios

    def _fingertip_spread(self, pts) -> float:
        xs = [pts[TIPS[i], 0] for i in range(1, 5)]
        return float(np.std(xs))

    def _pinch_ratio(self, pts) -> float:
        hand_size = self._dist(pts, WRIST, MIDDLE_MCP) + 1e-6
        return self._dist(pts, THUMB_TIP, INDEX_TIP) / hand_size

    # ── classifier ──

    def _classify(self, pts, handed: str) -> Tuple[str, float]:
        exts, ratios = self._all_fingers_status(pts, handed)
        thumb, index, middle, ring, pinky = exts
        spread  = self._fingertip_spread(pts)
        pinch_r = self._pinch_ratio(pts)
        four_up = index and middle and ring and pinky
        all_up  = thumb and four_up

        # ── HELP ──
        # All 5 fingers extended AND spread apart
        if all_up and spread > 0.06:
            conf = min(1.0, spread / 0.10)   # stronger spread → higher conf
            return "HELP", round(conf, 2)

        # ── STOP ───
        # 4 fingers extended, held together (low spread), thumb tucked OR alongside
        if four_up and spread < 0.055:
            conf = min(1.0, (0.055 - spread) / 0.03 + 0.7)
            return "STOP", round(conf, 2)

        # ── THUMBS_UP ───
        # Thumb clearly extended, all four fingers curled
        if thumb and not index and not middle and not ring and not pinky:
            conf = min(1.0, ratios[0] / 1.8)
            return "THUMBS_UP", round(conf, 2)

        # ── OK ───
        # Thumb and index pinched together, middle/ring/pinky extended
        if pinch_r < 0.22 and middle and ring and pinky:
            conf = min(1.0, (0.22 - pinch_r) / 0.12 + 0.75)
            return "OK", round(conf, 2)

        # ── _FIST (internal – used for EMERGENCY pump counting) ───────────
        # All four fingers curled, thumb wrapped over or alongside
        if not index and not middle and not ring and not pinky:
            avg_curl = sum(1 / (r + 1e-6) for r in ratios[1:]) / 4
            conf     = min(1.0, avg_curl * 0.6)
            return "_FIST", round(conf, 2)

        return "NONE", 0.0
