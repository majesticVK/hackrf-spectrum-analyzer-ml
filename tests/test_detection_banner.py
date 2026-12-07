"""Tests for detection-banner interpretation and gating (pure logic, no Qt)."""

from __future__ import annotations

from collections import deque

from gui.detection_banner import interpret_detection, confirmed, CONFIDENCE_FLOOR

GROUPS = {"2.4 GHz hopper": ["bluetooth", "rc_drone"]}


def _p(**kw):
    return list(kw.items())


def test_single_wifi_signal():
    d = interpret_detection(_p(wifi_2g4=0.9, bluetooth=0.05, rc_drone=0.03,
                               wifi_5g=0.01, background_noise=0.0, **{"4g": 0.01}), GROUPS)
    assert d.text == "WIFI 2.4 GHz DETECTED"
    assert not d.alert
    assert "+" not in d.text


def test_drone_dominant_is_reported_as_neutral_hopper():
    # The model leaning 'rc_drone' must NOT produce a red DRONE alarm, because it
    # cannot be told apart from Bluetooth. Neutral hopper, no alert.
    d = interpret_detection(_p(rc_drone=0.58, bluetooth=0.34, wifi_2g4=0.05,
                               wifi_5g=0.02, background_noise=0.0, **{"4g": 0.01}), GROUPS)
    assert d.text == "2.4 GHz HOPPER DETECTED"
    assert d.alert is False
    assert "drone" in d.subtitle


def test_hopper_split_is_not_a_false_combo():
    d = interpret_detection(_p(rc_drone=0.55, bluetooth=0.37, wifi_2g4=0.05,
                               wifi_5g=0.02, background_noise=0.0, **{"4g": 0.01}), GROUPS)
    assert d.text == "2.4 GHz HOPPER DETECTED"
    assert "+" not in d.text


def test_bluetooth_dominant_still_neutral_hopper():
    d = interpret_detection(_p(bluetooth=0.55, rc_drone=0.30, wifi_2g4=0.10,
                               wifi_5g=0.03, background_noise=0.0, **{"4g": 0.02}), GROUPS)
    assert d.text == "2.4 GHz HOPPER DETECTED"
    assert "bluetooth" in d.subtitle


def test_two_distinct_sources_make_a_combo():
    d = interpret_detection(_p(wifi_2g4=0.50, rc_drone=0.30, bluetooth=0.13,
                               wifi_5g=0.04, background_noise=0.01, **{"4g": 0.02}), GROUPS)
    assert d.text == "WIFI 2.4 GHz + 2.4 GHz HOPPER DETECTED"
    assert not d.alert  # neither WiFi nor the neutral hopper raises a red alarm


def test_background_noise_is_no_signal():
    d = interpret_detection(_p(background_noise=0.82, wifi_2g4=0.07, wifi_5g=0.03,
                               bluetooth=0.02, rc_drone=0.01, **{"4g": 0.05}), GROUPS)
    assert d.text == "NO SIGNAL"
    assert d.key == "background_noise"


def test_weak_second_source_is_not_a_combo():
    d = interpret_detection(_p(wifi_5g=0.80, wifi_2g4=0.10, bluetooth=0.05,
                               rc_drone=0.03, background_noise=0.0, **{"4g": 0.02}), GROUPS)
    assert d.text == "WIFI 5 GHz DETECTED"
    assert "+" not in d.text


def test_empty_probabilities_is_idle():
    d = interpret_detection([], GROUPS)
    assert d.text == "AWAITING SIGNAL"
    assert d.confidence == 0.0


# -- gating -----------------------------------------------------------------
def test_confirmed_requires_confidence_floor():
    recent = deque(["wifi_2g4"] * 5, maxlen=5)
    assert confirmed(recent, "wifi_2g4", CONFIDENCE_FLOOR - 0.01) is False
    assert confirmed(recent, "wifi_2g4", CONFIDENCE_FLOOR + 0.01) is True


def test_confirmed_requires_persistence():
    recent = deque(["wifi_2g4", "", ""], maxlen=5)  # only seen once
    assert confirmed(recent, "wifi_2g4", 0.9) is False
    recent = deque(["wifi_2g4", "wifi_2g4", "wifi_2g4"], maxlen=5)
    assert confirmed(recent, "wifi_2g4", 0.9) is True


def test_confirmed_rejects_empty_key():
    assert confirmed(deque(["", "", ""]), "", 0.99) is False
