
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

INFERENCE_SIZE = (320, 240)   # width × height fed to MediaPipe
SKIP_FRAMES    = 2            # run inference every N frames (1 = every frame)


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

    # ── public ───────────────────────────────────────────────────────────────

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

    # ── geometry helpers ─────────────────────────────────────────────────────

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
        hand_size = self._dist(pts, WRIST, MIDDLE_MCP) + 1e-6
        tip_pts   = pts[TIPS, :2]          # shape (5, 2)
        total, n  = 0.0, 0
        for i in range(5):
            for j in range(i + 1, 5):
                total += float(np.linalg.norm(tip_pts[i] - tip_pts[j]))
                n += 1
        return (total / n) / hand_size     # normalised mean pairwise distance

    def _pinch_ratio(self, pts) -> float:
        hand_size = self._dist(pts, WRIST, MIDDLE_MCP) + 1e-6
        return self._dist(pts, THUMB_TIP, INDEX_TIP) / hand_size

    def _thumb_up_check(self, pts) -> float:
        # Vector from wrist to middle-MCP = palm direction
        palm_vec  = pts[MIDDLE_MCP, :2] - pts[WRIST, :2]
        palm_len  = float(np.linalg.norm(palm_vec)) + 1e-6
        palm_unit = palm_vec / palm_len

        # Project thumb tip relative to wrist onto palm direction
        tip_vec  = pts[THUMB_TIP, :2] - pts[WRIST, :2]
        proj     = float(np.dot(tip_vec, palm_unit)) / palm_len  # 0-1 along palm

        # Also check thumb tip is far from the index/middle MCP area (not tucked)
        tuck_dist = self._dist(pts, THUMB_TIP, INDEX_MCP)
        hand_size = self._dist(pts, WRIST, MIDDLE_MCP) + 1e-6

        # Score: thumb tip should be in the upper portion (>0.8 palm length)
        # and not tucked against the index knuckle
        extend_score = max(0.0, proj - 0.7) / 0.5          # 0→1 as proj goes 0.7→1.2
        tuck_score   = min(1.0, tuck_dist / (hand_size * 0.8))  # 0 if tucked
        return extend_score * tuck_score

    # ── classifier ───────────────────────────────────────────────────────────

    def _classify(self, pts, handed: str) -> Tuple[str, float]:
        exts, ratios = self._all_fingers_status(pts, handed)
        thumb, index, middle, ring, pinky = exts
        spread  = self._fingertip_spread(pts)   # normalised mean pairwise tip dist
        pinch_r = self._pinch_ratio(pts)
        four_up = index and middle and ring and pinky
        all_up  = thumb and four_up

        # ── THUMBS_UP ────────────────────────────────────────────────────
        # Must be checked BEFORE HELP/STOP because a raised thumb with
        # curled fingers can sometimes trigger extension ratios ambiguously.
        #
        # Conditions:
        #   • The four non-thumb fingers are ALL curled (not extended)
        #   • The thumb tip projects clearly above the palm line
        thumb_up_score = self._thumb_up_check(pts)
        fingers_curled = not index and not middle and not ring and not pinky
        if fingers_curled and thumb_up_score > 0.25:
            conf = min(1.0, 0.7 + thumb_up_score * 0.6)
            return "THUMBS_UP", round(conf, 2)

        # ── OK ───────────────────────────────────────────────────────────
        # Thumb and index tips close together (pinched), middle/ring/pinky
        # clearly extended.
        #
        # pinch_r < 0.28  →  tips are within ~28% of hand size of each other.
        # We deliberately do NOT require thumb to pass the extension test
        # because during OK the thumb bends toward the index.
        if pinch_r < 0.28 and middle and ring and pinky:
            # Extra guard: index tip must also be close to thumb tip
            # (rules out cases where index is extended but thumb is far)
            idx_thumb = self._dist(pts, INDEX_TIP, THUMB_TIP)
            hand_size = self._dist(pts, WRIST, MIDDLE_MCP) + 1e-6
            if idx_thumb / hand_size < 0.30:
                conf = min(1.0, (0.30 - pinch_r) / 0.15 + 0.72)
                return "OK", round(conf, 2)

        # ── HELP ─────────────────────────────────────────────────────────
        # All 5 fingers extended AND well spread (open palm facing camera,
        # or hand raised with fingers apart).
        #
        # spread > 0.45  →  mean pairwise tip distance is >45% of hand size.
        # This is a generous threshold — a relaxed open palm easily hits 0.5+.
        if all_up and spread > 0.45:
            conf = min(1.0, spread / 0.70)
            return "HELP", round(conf, 2)

        # ── STOP ─────────────────────────────────────────────────────────
        # Four fingers extended and held together (low spread), thumb
        # tucked to the side. Spread < 0.38 means fingers are close together.
        if four_up and not thumb and spread < 0.38:
            conf = min(1.0, (0.38 - spread) / 0.15 + 0.72)
            return "STOP", round(conf, 2)

        # ── _FIST (internal – used for EMERGENCY pump counting) ───────────
        # All four fingers clearly curled, thumb can be anywhere.
        if not index and not middle and not ring and not pinky:
            avg_ratio = sum(ratios[1:]) / 4
            # Low ratio means tips are close to MCPs → strong fist
            conf = min(1.0, max(0.0, (1.3 - avg_ratio) / 0.5))
            return "_FIST", round(conf, 2)

        return "NONE", 0.0
