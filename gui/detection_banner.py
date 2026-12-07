"""A sci-fi 'signal detection' HUD banner for the live classifier output.

Renders the model's prediction as a big, colour-coded status with a confidence
bar and a neon glow. Two deliberate honesty rules live here:

* The 2.4 GHz frequency hopper (Bluetooth vs the RC drone) cannot be told apart
  reliably by the model, so it is reported as a neutral ``2.4 GHz HOPPER`` with
  the best guess in small print -- never a false ``DRONE DETECTED`` on Bluetooth.
* A detection is only shown once it is confident AND has persisted for a couple
  of seconds (``confirmed``); otherwise the HUD reads ``SCANNING``. This removes
  flicker and single-frame false positives, and leans on a real cue -- a bound
  drone transmits continuously while ambient Bluetooth is sporadic.

``interpret_detection`` and ``confirmed`` are pure functions, unit-tested apart
from Qt.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from PyQt6.QtCore import Qt, QPropertyAnimation, QEasingCurve
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
)


# label -> (display name, accent colour, raises an alert pulse)
_STYLE = {
    "rc_drone": ("DRONE", "#ff5c7a", True),
    "bluetooth": ("BLUETOOTH", "#4aa8ff", False),
    "wifi_2g4": ("WIFI 2.4 GHz", "#29d3ff", False),
    "wifi_5g": ("WIFI 5 GHz", "#31e6c6", False),
    "4g": ("4G / LTE", "#b48cff", False),
    "background_noise": ("NO SIGNAL", "#5fd39a", False),
}
_SUBTITLE = {
    "wifi_2g4": "2.4 GHz WLAN",
    "wifi_5g": "5 GHz WLAN",
    "4g": "cellular band",
    "background_noise": "no active transmission",
}
# A multi-member reporting group (e.g. bluetooth+rc_drone) is shown with a
# neutral name and caution colour instead of a specific, unreliable label.
_GROUP_DISPLAY = {"2.4 GHz hopper": "2.4 GHz HOPPER"}
_COMBO_COLOR = "#ffd25a"
_CAUTION_COLOR = "#ffd25a"
_IDLE_COLOR = "#5d7188"

# Gating: a detection must clear this grouped-confidence floor and appear in at
# least NEEDED of the last WINDOW updates (~0.7 s each) before it is shown.
CONFIDENCE_FLOOR = 0.55
PERSIST_NEEDED = 3
PERSIST_WINDOW = 5


@dataclass(frozen=True)
class Detection:
    """A rendered detection verdict."""

    text: str
    subtitle: str
    color: str
    alert: bool
    confidence: float
    key: str = ""  # primary category key used for persistence gating


def _friendly(label: str) -> tuple[str, str, bool]:
    return _STYLE.get(label, (label.upper(), "#8ea4bd", False))


def _category(key: str, winner: dict, groups) -> tuple[str, str, bool, bool]:
    """Return (display name, colour, alert, is_group) for a group/label key."""
    members = (groups or {}).get(key, [])
    if len(members) > 1:
        return _GROUP_DISPLAY.get(key, key.upper()), _CAUTION_COLOR, False, True
    name, color, alert = _friendly(winner[key])
    return name, color, alert, False


def confirmed(recent_keys, key: str, confidence: float, *,
              floor: float = CONFIDENCE_FLOOR, needed: int = PERSIST_NEEDED) -> bool:
    """True when a detection is confident and has persisted across recent frames."""
    if not key or confidence < floor:
        return False
    return sum(1 for recent in recent_keys if recent == key) >= needed


def interpret_detection(probabilities, groups=None, *, combo_threshold: float = 0.30) -> Detection:
    """Turn model probabilities into a human detection verdict.

    ``probabilities`` is an iterable of ``(label, probability)``. ``groups`` maps a
    reporting group to its member labels. A single 2.4 GHz hopper (probability
    split across bluetooth and rc_drone) is reported as one neutral hopper
    category, never as two signals and never as a specific ``DRONE`` alarm.
    """
    probs = {str(label): float(prob) for label, prob in probabilities}
    if not probs:
        return Detection("AWAITING SIGNAL", "no classification yet", _IDLE_COLOR, False, 0.0, "")

    label_group = {member: group for group, members in (groups or {}).items() for member in members}

    def group_key(label: str) -> str:
        return label_group.get(label, label)

    mass: dict[str, float] = {}
    winner: dict[str, str] = {}
    for label, prob in probs.items():
        key = group_key(label)
        mass[key] = mass.get(key, 0.0) + prob
        if key not in winner or prob > probs[winner[key]]:
            winner[key] = label
    ranked = sorted(mass.items(), key=lambda item: item[1], reverse=True)

    primary_key, primary_mass = ranked[0]
    if winner[primary_key] == "background_noise":
        return Detection("NO SIGNAL", "background noise floor",
                         _STYLE["background_noise"][1], False, primary_mass, "background_noise")

    primary_name, primary_color, primary_alert, primary_is_group = _category(primary_key, winner, groups)

    # A genuine second source must come from a DIFFERENT group.
    secondary_key = None
    for key, key_mass in ranked[1:]:
        if winner[key] == "background_noise":
            continue
        if key_mass >= combo_threshold:
            secondary_key = key
        break

    if secondary_key is not None:
        secondary_name, _, secondary_alert, _ = _category(secondary_key, winner, groups)
        text = f"{primary_name} + {secondary_name} DETECTED"
        alert = primary_alert or secondary_alert
        color = "#ff5c7a" if alert else _COMBO_COLOR
        subtitle = f"2 active sources · {secondary_name.lower()} {mass[secondary_key] * 100:.0f}%"
        # With two genuine sources the "signal present" confidence is their
        # combined mass, so a legitimate split does not read as low confidence.
        confidence = min(1.0, primary_mass + mass[secondary_key])
        return Detection(text, subtitle, color, alert, confidence, primary_key)

    if primary_is_group:
        best = winner[primary_key]
        best_name, _, _ = _friendly(best)
        subtitle = f"Bluetooth or drone · best guess {best_name.lower()} {probs[best] * 100:.0f}%"
    else:
        subtitle = _SUBTITLE.get(winner[primary_key], "")
    return Detection(f"{primary_name} DETECTED", subtitle, primary_color, primary_alert,
                     primary_mass, primary_key)


class DetectionBanner(QFrame):
    """Prominent HUD showing the live detection verdict, with confidence gating."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("detectionHud")
        self._recent_keys: deque[str] = deque(maxlen=PERSIST_WINDOW)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)  # room for the glow to spill

        self._card = QFrame()
        self._card.setObjectName("detectionCard")
        card = QVBoxLayout(self._card)
        card.setContentsMargins(18, 14, 18, 16)
        card.setSpacing(9)

        caption = QLabel("◈  SIGNAL DETECTION")
        caption.setObjectName("hudCaption")
        caption_font = QFont("Cascadia Mono", 9)
        caption_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 3)
        caption.setFont(caption_font)
        card.addWidget(caption)

        status_row = QHBoxLayout()
        status_row.setSpacing(10)
        self._dot = QLabel("◉")
        self._dot.setFont(QFont("Segoe UI", 18))
        self._status = QLabel("AWAITING SIGNAL")
        status_font = QFont("Segoe UI Semibold", 18)
        status_font.setWeight(QFont.Weight.ExtraBold)
        status_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.5)
        self._status.setFont(status_font)
        self._status.setWordWrap(True)
        status_row.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignVCenter)
        status_row.addWidget(self._status, 1)
        card.addLayout(status_row)

        meter_row = QHBoxLayout()
        meter_row.setSpacing(10)
        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(6)
        self._percent = QLabel("—")
        self._percent.setFont(QFont("Cascadia Mono", 10))
        self._percent.setMinimumWidth(42)
        self._percent.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        meter_row.addWidget(self._bar, 1)
        meter_row.addWidget(self._percent, 0)
        card.addLayout(meter_row)

        self._subtitle = QLabel("load a model to begin")
        self._subtitle.setObjectName("hudSubtitle")
        self._subtitle.setFont(QFont("Cascadia Mono", 9))
        self._subtitle.setWordWrap(True)
        card.addWidget(self._subtitle)

        outer.addWidget(self._card)

        self._glow = QGraphicsDropShadowEffect(self)
        self._glow.setOffset(0, 0)
        self._glow.setBlurRadius(16)
        self._glow.setColor(QColor(_IDLE_COLOR))
        self._card.setGraphicsEffect(self._glow)

        self._pulse = QPropertyAnimation(self._glow, b"blurRadius", self)
        self._pulse.setDuration(1150)
        self._pulse.setLoopCount(-1)
        self._pulse.setKeyValueAt(0.0, 14)
        self._pulse.setKeyValueAt(0.5, 34)
        self._pulse.setKeyValueAt(1.0, 14)
        self._pulse.setEasingCurve(QEasingCurve.Type.InOutSine)

        self._apply(_IDLE_COLOR, alert=False)

    # -- public API ---------------------------------------------------------
    def show_idle(self, text: str = "AWAITING SIGNAL", subtitle: str = "load a model to begin") -> None:
        self._recent_keys.clear()
        self._render(Detection(text, subtitle, _IDLE_COLOR, False, 0.0, ""), show_meter=False)

    def show_prediction(self, prediction, groups=None) -> None:
        probabilities = getattr(prediction, "probabilities", None)
        if not probabilities:
            label = getattr(prediction, "label", "")
            confidence = float(getattr(prediction, "confidence", 0.0))
            probabilities = [(label, confidence)] if label else []
        detection = interpret_detection(probabilities, groups)

        # "No signal" is a safe state and shown immediately; anything else must
        # clear the confidence floor and persist before it is confirmed.
        if detection.key == "background_noise":
            self._recent_keys.clear()
            self._render(detection, show_meter=True)
            return
        strong = detection.confidence >= CONFIDENCE_FLOOR
        self._recent_keys.append(detection.key if strong else "")
        if confirmed(self._recent_keys, detection.key, detection.confidence):
            self._render(detection, show_meter=True)
        else:
            self._render(Detection("SCANNING…", "acquiring a stable signal…",
                                   _IDLE_COLOR, False, detection.confidence, ""), show_meter=False)

    # -- rendering ----------------------------------------------------------
    def _render(self, detection: Detection, *, show_meter: bool) -> None:
        self._status.setText(detection.text)
        self._subtitle.setText(detection.subtitle)
        if show_meter:
            self._bar.show()
            self._percent.show()
            self._bar.setValue(int(round(max(0.0, min(1.0, detection.confidence)) * 100)))
            self._percent.setText(f"{detection.confidence * 100:.0f}%")
        else:
            self._bar.hide()
            self._percent.hide()
        self._apply(detection.color, detection.alert)

    def _apply(self, color: str, alert: bool) -> None:
        self.setStyleSheet(
            "QFrame#detectionHud { background: transparent; }"
            "QFrame#detectionCard {"
            "  background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #0f2032, stop:1 #0a1622);"
            f"  border: 1px solid {color}; border-left: 5px solid {color}; border-radius: 12px;"
            "}"
            f"QLabel#hudCaption {{ color: {color}; }}"
            "QLabel#hudSubtitle { color: #8ea4bd; }"
            "QProgressBar { background: #0b1420; border: none; border-radius: 3px; }"
            f"QProgressBar::chunk {{ background: {color}; border-radius: 3px; }}"
        )
        self._dot.setStyleSheet(f"color: {color};")
        self._status.setStyleSheet(f"color: {color};")
        self._percent.setStyleSheet(f"color: {color};")
        self._glow.setColor(QColor(color))
        if alert:
            if self._pulse.state() != QPropertyAnimation.State.Running:
                self._pulse.start()
        else:
            self._pulse.stop()
            self._glow.setBlurRadius(16)
