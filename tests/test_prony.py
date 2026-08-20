"""Unit tests for prony.analyze_buffer using synthetic signals (no data files)."""

import numpy as np

from od_federate.prony import FrequencyOscillationDetector, analyze_buffer


def _damped_oscillation(
    n=300, fs=10.0, start_idx=50, freq=1.5, damping=0.05, amp=0.5, seed=1
):
    t = np.arange(n) / fs
    rng = np.random.RandomState(seed)
    base = 60.0 + rng.normal(0.0, 1e-4, n)
    mask = (np.arange(n) >= start_idx).astype(float)
    local_t = np.maximum(t - start_idx / fs, 0.0)
    osc = amp * np.sin(2 * np.pi * freq * local_t) * np.exp(-damping * local_t) * mask
    return (base + osc).reshape(-1, 1)


def test_event_detected_with_modes():
    buf = _damped_oscillation()
    events = analyze_buffer(
        buf,
        sample_rate=10.0,
        prony_order=10,
        prony_window_sec=90.0,
        detection_window_sec=5.0,
    )
    assert len(events) >= 1
    ev = events[0]
    assert ev["voted_units"]
    assert ev["modes"]
    assert 0.0 < ev["modes"][0]["frequency_hz"] < 5.0


def test_no_event_on_flat_signal():
    n = 300
    rng = np.random.RandomState(0)
    buf = (60.0 + rng.normal(0.0, 1e-5, n)).reshape(-1, 1)
    events = analyze_buffer(
        buf,
        sample_rate=10.0,
        prony_order=10,
        prony_window_sec=90.0,
        detection_window_sec=5.0,
    )
    assert events == []


def test_cooldown_suppresses_second_trigger_across_windows():
    n = 200
    fs = 10.0
    t = np.arange(n) / fs
    rng = np.random.RandomState(0)
    base = 60.0 + rng.normal(0.0, 1e-4, n)

    def damped(start_idx):
        mask = (np.arange(n) >= start_idx).astype(float)
        local_t = np.maximum(t - start_idx / fs, 0.0)
        return 0.5 * np.sin(2 * np.pi * 1.5 * local_t) * np.exp(-0.05 * local_t) * mask

    buf = (base + damped(50) + damped(150)).reshape(-1, 1)
    detector = FrequencyOscillationDetector(
        sample_rate=10.0,
        threshold1=0.01,
        threshold2=0.01,
        window_sec=2.0,
        voting_threshold=1,
        cooldown_sec=50.0,
    )
    first = analyze_buffer(
        buf[:100],
        sample_rate=10.0,
        prony_order=10,
        prony_window_sec=5.0,
        detection_window_sec=2.0,
        detector=detector,
        buffer_offset=0,
    )
    second = analyze_buffer(
        buf[100:],
        sample_rate=10.0,
        prony_order=10,
        prony_window_sec=5.0,
        detection_window_sec=2.0,
        detector=detector,
        buffer_offset=100,
    )
    assert len(first) + len(second) == 1
