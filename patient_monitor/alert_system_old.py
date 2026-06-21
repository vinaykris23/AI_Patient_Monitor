

import logging
import queue
import smtplib
import threading
import time
from dataclasses import dataclass, field
from email.mime.text import MIMEText
from typing import Callable, Optional

import requests

logger = logging.getLogger("PatientMonitor.AlertSystem")


# ─── pyttsx3 voice engine

class _VoiceWorker:


    def __init__(self, rate: int = 150, volume: float = 1.0, voice_id: str = ""):
        self._rate     = rate
        self._volume   = volume
        self._voice_id = voice_id
        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        self._thread: Optional[threading.Thread] = None
        self._engine   = None
        self._ready    = threading.Event()
        self._running  = False

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._run, name="VoiceWorker", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5)   # wait for engine init

    def stop(self):
        self._running = False
        self._queue.put((0, "", True))   # sentinel to unblock the thread

    def speak(self, text: str, priority: bool = False):
        
        if not self._running:
            return
        prio = 0 if priority else 1
        self._queue.put((prio, text, False))

    def _run(self):
        try:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate",   self._rate)
            self._engine.setProperty("volume", self._volume)

            # Optional: set specific voice (e.g. a female voice index)
            if self._voice_id:
                self._engine.setProperty("voice", self._voice_id)
            else:
                # Auto-pick: prefer a voice whose name contains "english"
                voices = self._engine.getProperty("voices")
                for v in voices:
                    if "english" in v.name.lower() or "en" in v.id.lower():
                        self._engine.setProperty("voice", v.id)
                        break

            self._ready.set()
            logger.info("pyttsx3 voice engine initialised.")

            while self._running:
                try:
                    prio, text, stop = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                if stop:
                    break
                if text:
                    self._engine.say(text)
                    self._engine.runAndWait()

        except ImportError:
            logger.warning(
                "pyttsx3 not installed — voice alerts disabled. "
                "Run: pip install pyttsx3"
            )
            self._ready.set()
        except Exception as exc:
            logger.error("VoiceWorker error: %s", exc)
            self._ready.set()



@dataclass
class AlertConfig:
    # How many consecutive seconds of pain/stress before alerting
    stress_threshold_sec: float = 10.0
    pain_threshold_sec:   float = 5.0

    # Minimum seconds between repeat alerts (cool-down)
    alert_cooldown_sec: float = 30.0

    # Patient info shown in alerts
    patient_id:   str = "P-001"
    patient_name: str = "Patient"
    room:         str = "Room 101"

    # ── Voice (pyttsx3) settings ──────────────────────────────────────────
    voice_enabled:     bool  = True
    voice_rate:        int   = 148        # words per minute (120-180 is natural)
    voice_volume:      float = 1.0        # 0.0 - 1.0
    voice_id:          str   = ""         # leave empty for auto-select
    voice_repeat_sec:  float = 15.0       # repeat CRITICAL speech every N seconds

    # ── Email settings (leave empty to disable) ──
    smtp_host:      str = ""
    smtp_port:      int = 587
    smtp_user:      str = ""
    smtp_password:  str = ""
    alert_email_to: str = ""

    # ── Webhook settings (leave empty to disable) ──
    webhook_url:    str = ""
    webhook_token:  str = ""


@dataclass
class Alert:
    level:   str    # "WARNING" | "CRITICAL"
    reason:  str
    emotion: str
    gesture: str
    timestamp: float = field(default_factory=time.time)

    def summary(self) -> str:
        ts = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        return (f"[{ts}] {self.level} | {self.reason} | "
                f"emotion={self.emotion} gesture={self.gesture}")

    def voice_message(self, patient_name: str, room: str) -> str:
        """Human-friendly spoken message for this alert."""
        if self.level == "CRITICAL":
            if "gesture" in self.reason.lower():
                gesture_name = self.gesture.replace("_", " ").lower()
                return (
                    f"Critical emergency! {patient_name} in {room} "
                    f"is signalling {gesture_name}. "
                    f"Immediate assistance required!"
                )
            else:
                return (
                    f"Critical alert! {patient_name} in {room} "
                    f"has been showing signs of {self.emotion} "
                    f"for an extended period. Please attend immediately!"
                )
        else:
            return (
                f"Warning. {patient_name} in {room} "
                f"appears to be experiencing {self.emotion}. "
                f"Please check on the patient."
            )


class AlertSystem:
    
    PAIN_STRESS = {"pain", "stressed"}
    STRESS_ONLY = {"stressed", "angry", "sad"}

    def __init__(self, config: AlertConfig,
                 on_alert: Optional[Callable[[Alert], None]] = None):
        self.cfg       = config
        self._on_alert = on_alert

        # Timers
        self._pain_start:        Optional[float] = None
        self._stress_start:      Optional[float] = None
        self._last_alert:        Optional[float] = None
        self._last_voice_repeat: Optional[float] = None

        self.active_alert:  Optional[Alert] = None
        self.alert_history: list = []

        # ── Voice worker ─────────────────────────────────────────────────
        self._voice = _VoiceWorker(
            rate     = config.voice_rate,
            volume   = config.voice_volume,
            voice_id = config.voice_id,
        )
        if config.voice_enabled:
            self._voice.start()
            logger.info("Voice alert system started.")

    # ── public ───────────────────────────────────────────────────────────────

    def update(self, emotion: str, gesture: str) -> Optional[Alert]:
        now   = time.time()
        alert = None

        # ── Thumbs-up clears active alert ─────────────────────────────────
        if gesture == "THUMBS_UP" and self.active_alert:
            logger.info("Patient signalled OK (thumbs-up). Alert cleared.")
            self._speak("Alert cleared. Patient is okay.", priority=True)
            self._clear_alert()
            return None

        # ── Emergency gesture → immediate CRITICAL alert ──────────────────
        if gesture in {"HELP", "EMERGENCY"}:
            alert = Alert(
                level   = "CRITICAL",
                reason  = f"Emergency gesture detected: {gesture}",
                emotion = emotion,
                gesture = gesture,
            )

        # ── Pain detected ─────────────────────────────────────────────────
        elif emotion == "pain":
            if self._pain_start is None:
                self._pain_start = now
            elif now - self._pain_start >= self.cfg.pain_threshold_sec:
                alert = Alert(
                    level   = "CRITICAL",
                    reason  = f"Pain detected for {now - self._pain_start:.0f}s",
                    emotion = emotion,
                    gesture = gesture,
                )
        else:
            self._pain_start = None

        # ── Stress / anxiety detected ─────────────────────────────────────
        if emotion in self.STRESS_ONLY and not alert:
            if self._stress_start is None:
                self._stress_start = now
            elif now - self._stress_start >= self.cfg.stress_threshold_sec:
                alert = Alert(
                    level   = "WARNING",
                    reason  = f"Continuous stress/distress for {now - self._stress_start:.0f}s",
                    emotion = emotion,
                    gesture = gesture,
                )
        elif emotion not in self.STRESS_ONLY:
            self._stress_start = None

        if alert:
            if (self._last_alert is None or
                    now - self._last_alert >= self.cfg.alert_cooldown_sec):
                self._fire(alert)
            else:
                if alert.level == "CRITICAL" and self.cfg.voice_enabled:
                    self._maybe_repeat_voice(alert, now)

            self.active_alert = alert

        elif emotion not in {*self.PAIN_STRESS, *self.STRESS_ONLY}:
            self.active_alert = None

        return self.active_alert

    def draw_overlay(self, frame, alert: Optional[Alert]):
        
        import cv2
        if not alert:
            return
        colour = (0, 0, 220) if alert.level == "CRITICAL" else (0, 140, 255)
        banner = f"!!! {alert.level}: {alert.reason} !!!"
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 60), (w, h), colour, -1)
        cv2.putText(frame, banner, (10, h - 18),
                    cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2)

    def release(self):
        
        self._voice.stop()

    

    def _fire(self, alert: Alert):
        self._last_alert        = time.time()
        self._last_voice_repeat = time.time()
        self.alert_history.append(alert)
        logger.warning("ALERT FIRED: %s", alert.summary())

        if self._on_alert:
            try:
                self._on_alert(alert)
            except Exception as exc:
                logger.error("on_alert callback error: %s", exc)

    
        if self.cfg.voice_enabled:
            msg = alert.voice_message(self.cfg.patient_name, self.cfg.room)
            self._speak(msg, priority=(alert.level == "CRITICAL"))

    
        threading.Thread(target=self._dispatch, args=(alert,), daemon=True).start()

    def _maybe_repeat_voice(self, alert: Alert, now: float):
        
        if not self.cfg.voice_enabled:
            return
        if (self._last_voice_repeat is None or
                now - self._last_voice_repeat >= self.cfg.voice_repeat_sec):
            self._last_voice_repeat = now
            msg = alert.voice_message(self.cfg.patient_name, self.cfg.room)
            self._speak(msg, priority=True)
            logger.info("Voice alert repeated for active CRITICAL.")

    def _speak(self, text: str, priority: bool = False):
        
        if self.cfg.voice_enabled:
            self._voice.speak(text, priority=priority)

    def _clear_alert(self):
        self.active_alert        = None
        self._pain_start         = None
        self._stress_start       = None
        self._last_voice_repeat  = None

    def _dispatch(self, alert: Alert):
        
        self._send_email(alert)
        self._send_webhook(alert)

    def _send_email(self, alert: Alert):
        cfg = self.cfg
        if not all([cfg.smtp_host, cfg.smtp_user, cfg.smtp_password, cfg.alert_email_to]):
            return
        try:
            subject = f"[{alert.level}] Patient Alert - {cfg.patient_name} | {cfg.room}"
            body = (
                f"Patient Monitor Alert\n"
                f"{'=' * 50}\n"
                f"Patient : {cfg.patient_name} ({cfg.patient_id})\n"
                f"Room    : {cfg.room}\n"
                f"Level   : {alert.level}\n"
                f"Reason  : {alert.reason}\n"
                f"Emotion : {alert.emotion}\n"
                f"Gesture : {alert.gesture}\n"
                f"Time    : {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(alert.timestamp))}\n"
                f"\nPlease attend to the patient immediately."
            )
            msg            = MIMEText(body)
            msg["Subject"] = subject
            msg["From"]    = cfg.smtp_user
            msg["To"]      = cfg.alert_email_to

            with smtplib.SMTP(cfg.smtp_host, cfg.smtp_port) as server:
                server.ehlo()
                server.starttls()
                server.login(cfg.smtp_user, cfg.smtp_password)
                server.sendmail(cfg.smtp_user, [cfg.alert_email_to], msg.as_string())
            logger.info("Alert email sent to %s", cfg.alert_email_to)
        except Exception as exc:
            logger.error("Email send failed: %s", exc)

    def _send_webhook(self, alert: Alert):
        cfg = self.cfg
        if not cfg.webhook_url:
            return
        payload = {
            "patient_id":   cfg.patient_id,
            "patient_name": cfg.patient_name,
            "room":         cfg.room,
            "level":        alert.level,
            "reason":       alert.reason,
            "emotion":      alert.emotion,
            "gesture":      alert.gesture,
            "timestamp":    alert.timestamp,
        }
        headers = {}
        if cfg.webhook_token:
            headers["Authorization"] = f"Bearer {cfg.webhook_token}"
        try:
            resp = requests.post(cfg.webhook_url, json=payload,
                                 headers=headers, timeout=5)
            resp.raise_for_status()
            logger.info("Webhook sent: %s", resp.status_code)
        except Exception as exc:
            logger.error("Webhook failed: %s", exc)
