
import argparse
import logging
import sys
import time

import cv2

from alert_system import AlertConfig, AlertSystem
#from emotion_detector import EmotionDetector 
from emotion_detector_dl import EmotionDetector # model based 
from gesture_detector import GestureDetector

# ─── Logging ─────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("patient_monitor.log"),
    ],
)
logger = logging.getLogger("PatientMonitor")


# ─── HUD helpers ─────────

GESTURE_ICONS = {
    "HELP":      "🆘 HELP",
    "STOP":      "✋ STOP",
    "THUMBS_UP": "👍 OK / Clear",
    "OK":        "👌 OK Sign",
    "EMERGENCY": "🚨 EMERGENCY",
    "NONE":      "",
}

EMOTION_COLOURS = {
    "neutral":   (180, 180, 180),
    "happy":     (50,  220,  50),
    "sad":       (255, 140,   0),
    "angry":     (0,    50, 255),
    "surprised": (0,   220, 255),
    "pain":      (0,     0, 200),
    "stressed":  (0,   100, 255),
}


def draw_hud(frame, emotion_result, gesture_result, alert, fps: float,
             stress_sec: float, pain_sec: float, cfg: AlertConfig):
    """Render full heads-up display on the frame."""
    h, w = frame.shape[:2]

    # Semi-transparent top panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 110), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 160, 160), 1)

    # Patient info
    info = f"{cfg.patient_name}  |  {cfg.room}  |  ID: {cfg.patient_id}"
    cv2.putText(frame, info, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

    # Emotion
    if emotion_result:
        ec = EMOTION_COLOURS.get(emotion_result.emotion, (200, 200, 200))
        cv2.putText(frame,
                    f"Emotion : {emotion_result.emotion.upper()}"
                    f"  {emotion_result.confidence:.0%}",
                    (10, 60), cv2.FONT_HERSHEY_DUPLEX, 0.85, ec, 2)

    # Gesture
    if gesture_result and gesture_result.gesture != "NONE":
        gc = (0, 50, 255) if gesture_result.is_emergency else (60, 200, 60)
        cv2.putText(frame,
                    f"Gesture : {gesture_result.gesture}  {gesture_result.confidence:.0%}",
                    (10, 95), cv2.FONT_HERSHEY_DUPLEX, 0.85, gc, 2)

    # Stress / pain timers (bottom-left)
    if stress_sec > 0:
        cv2.putText(frame,
                    f"Stress timer: {stress_sec:.0f}s / {cfg.stress_threshold_sec:.0f}s",
                    (10, h - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 1)
    if pain_sec > 0:
        cv2.putText(frame,
                    f"Pain timer  : {pain_sec:.0f}s / {cfg.pain_threshold_sec:.0f}s",
                    (10, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 1)

    # Alert banner
    if alert:
        colour = (0, 0, 200) if alert.level == "CRITICAL" else (0, 120, 255)
        cv2.rectangle(frame, (0, h - 40), (w, h), colour, -1)
        banner = f"  {alert.level}: {alert.reason}"
        cv2.putText(frame, banner, (6, h - 10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.72, (255, 255, 255), 2)

    # Instructions (bottom-right)
    for i, txt in enumerate(["Q/ESC: Quit", "R: Reset alert", "S: Summary"]):
        cv2.putText(frame, txt, (w - 200, h - 80 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 140, 140), 1)


# ─── Main loop 

def run(source, cfg: AlertConfig):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Cannot open video source: %s", source)
        sys.exit(1)

    emotion_det = EmotionDetector(buffer_len=12)
    gesture_det = GestureDetector()
    alert_sys   = AlertSystem(cfg, on_alert=lambda a: logger.warning(a.summary()))

    fps_timer  = time.time()
    fps        = 0.0
    frame_cnt  = 0

    # Internal stress/pain timers (mirrors AlertSystem state for display)
    stress_start: float | None = None
    pain_start:   float | None = None

    logger.info("Patient Monitor started.  Source: %s", source)

    while True:
        ret, frame = cap.read()
        if not ret:
            if isinstance(source, str):   # end of file → loop
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        frame_cnt += 1
        now = time.time()

        elapsed = now - fps_timer
        if elapsed >= 1.0:
            fps = frame_cnt / elapsed
            frame_cnt = 0
            fps_timer = now

        # ── Detection 
        emotion_result = emotion_det.process_frame(frame)
        gesture_result = gesture_det.process_frame(frame)

        emotion = emotion_result.emotion if emotion_result else "neutral"
        gesture = gesture_result.gesture if gesture_result else "NONE"

        # ── Alert system 
        active_alert = alert_sys.update(emotion, gesture)

        # ── Local display timers 
        if emotion in {"stressed", "angry", "sad"}:
            if stress_start is None:
                stress_start = now
        else:
            stress_start = None

        if emotion == "pain":
            if pain_start is None:
                pain_start = now
        else:
            pain_start = None

        stress_sec = (now - stress_start) if stress_start else 0.0
        pain_sec   = (now - pain_start)   if pain_start   else 0.0

        # ── HUD ──────
        draw_hud(frame, emotion_result, gesture_result,
                 active_alert, fps, stress_sec, pain_sec, cfg)

        # Flash red border on emergency gesture
        if gesture_result and gesture_result.is_emergency:
            if int(now * 4) % 2:
                h2, w2 = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (w2 - 1, h2 - 1), (0, 0, 255), 10)

        cv2.imshow("Patient Monitor", frame)

        # ── Key handling 
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):       # Q or ESC
            break
        elif key == ord("r"):
            alert_sys._clear_alert()
            logger.info("Alerts manually reset.")
        elif key == ord("s"):
            print("\n── Alert History ──────────────────────────────────")
            for a in alert_sys.alert_history:
                print(" ", a.summary())
            print(f"  Total alerts: {len(alert_sys.alert_history)}\n")

    cap.release()
    emotion_det.release()
    gesture_det.release()
    alert_sys.release()          # stops the pyttsx3 voice worker cleanly
    cv2.destroyAllWindows()
    logger.info("Patient Monitor stopped.")


# ─── Interface

def build_config() -> AlertConfig:
    
    import os
    return AlertConfig(
        stress_threshold_sec = float(os.getenv("STRESS_SEC", 8)),
        pain_threshold_sec   = float(os.getenv("PAIN_SEC",   5)),
        alert_cooldown_sec   = float(os.getenv("COOLDOWN",  30)),
        patient_id           = os.getenv("PATIENT_ID",   "P-001"),
        patient_name         = os.getenv("PATIENT_NAME", "Patient"),
        room                 = os.getenv("ROOM",         "Room 101"),
        # Voice / pyttsx3
        voice_enabled        = os.getenv("VOICE_ENABLED", "1") not in ("0", "false", "no"),
        voice_rate           = int(os.getenv("VOICE_RATE",   148)),
        voice_volume         = float(os.getenv("VOICE_VOLUME", 1.0)),
        voice_id             = os.getenv("VOICE_ID",     ""),
        voice_repeat_sec     = float(os.getenv("VOICE_REPEAT", 15)),
        # Email (optional)
        smtp_host            = os.getenv("SMTP_HOST",    ""),
        smtp_port            = int(os.getenv("SMTP_PORT", 587)),
        smtp_user            = os.getenv("SMTP_USER",    ""),
        smtp_password        = os.getenv("SMTP_PASS",    ""),
        alert_email_to       = os.getenv("ALERT_EMAIL",  ""),
        # Webhook (optional)
        webhook_url          = os.getenv("WEBHOOK_URL",  ""),
        webhook_token        = os.getenv("WEBHOOK_TOKEN",""),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Patient Monitoring System")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--camera", type=int, default=0,
                     help="Webcam index (default 0)")
    grp.add_argument("--source", type=str,
                     help="Path to a video file")
    args = parser.parse_args()

    source = args.source if args.source else args.camera
    run(source, build_config())
