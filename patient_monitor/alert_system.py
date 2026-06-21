

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

logger = logging.getLogger("PatientMonitor.AlertSystem")

# ─── pyttsx3 voice engine 

class _VoiceWorker:
    
    def __init__(self, rate: int = 148, volume: float = 1.0, voice_id: str = ""):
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
        self._ready.wait(timeout=5)

    def stop(self):
        self._running = False
        self._queue.put((0, "", True))   # sentinel to unblock the loop

    def speak(self, text: str, priority: bool = False):
        """Queue text for speaking. priority=True jumps the queue."""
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

            if self._voice_id:
                self._engine.setProperty("voice", self._voice_id)
            else:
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
            logger.warning("pyttsx3 not installed — voice alerts disabled. Run: pip install pyttsx3")
            self._ready.set()
        except Exception as exc:
            logger.error("VoiceWorker error: %s", exc)
            self._ready.set()


# ─── Configuration ───

@dataclass
class AlertConfig:
  
    stress_threshold_sec: float = 8.0
    pain_threshold_sec:   float = 5.0
    alert_cooldown_sec:   float = 30.0

    # Patient info (used in voice messages)
    patient_id:   str = "P-001"
    patient_name: str = "Patient"
    room:         str = "Room 101"

  
    voice_enabled:    bool  = True
    voice_rate:       int   = 148
    voice_volume:     float = 1.0
    voice_id:         str   = ""
    voice_repeat_sec: float = 15.0


# ─── Alert recorded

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


# ─── Main alert 

class AlertSystem:
    

    PAIN_STRESS = {"pain", "stressed"}
    STRESS_ONLY = {"stressed", "angry", "sad"}

    def __init__(self, config: AlertConfig,
                 on_alert: Optional[Callable[[Alert], None]] = None):
        self.cfg       = config
        self._on_alert = on_alert

        self._pain_start:        Optional[float] = None
        self._stress_start:      Optional[float] = None
        self._last_alert:        Optional[float] = None
        self._last_voice_repeat: Optional[float] = None

        self.active_alert:  Optional[Alert] = None
        self.alert_history: list = []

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

        # Thumbs-up clears any active alert
        if gesture == "THUMBS_UP" and self.active_alert:
            logger.info("Patient signalled OK (thumbs-up). Alert cleared.")
            self._speak("Alert cleared. Patient is okay.", priority=True)
            self._clear_alert()
            return None

        # Emergency gesture → immediate CRITICAL
        if gesture in {"HELP", "EMERGENCY"}:
            alert = Alert(
                level   = "CRITICAL",
                reason  = f"Emergency gesture detected: {gesture}",
                emotion = emotion,
                gesture = gesture,
            )

        # Pain detected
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

        # Stress / anxiety detected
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

        # Throttle duplicate alerts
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
        """Stop the voice worker cleanly on exit."""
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
