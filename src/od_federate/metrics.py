"""Oscillation-detection performance metrics.

Given detected events (from the
OD federate output) and a ground-truth event list, compute per-event detection
latency (cycles), frequency accuracy (%), amplitude accuracy (%), plus binary
false-alarm / missed-detection.

detected event keys: start_time_sec, reporting_time_sec, frequency_hz, amplitude
truth event keys:    start_time_sec, frequency_hz, amplitude, damping_ratio
"""

import math
from typing import Any, Dict, List, Optional


def single_event_metrics(
    detected: Optional[Dict[str, float]],
    truth: Optional[Dict[str, float]],
) -> Dict[str, Any]:
    """Metrics for one (detected, truth) pair; either side may be None."""
    has_true = truth is not None
    has_det = detected is not None

    if not (has_true and has_det):
        return {
            "false_alarm": 1 if (not has_true and has_det) else 0,
            "missed_detection": 1 if (has_true and not has_det) else 0,
            "detection_latency_cycles": None,
            "frequency_accuracy_pct": None,
            "amplitude_accuracy_pct": None,
            "damping_accuracy_pct": None,
        }

    true_freq = float(truth["frequency_hz"])
    cycle_time = 1.0 / true_freq
    true_start_time = float(truth["start_time_sec"])

    detection_latency = (
        float(detected["reporting_time_sec"]) - true_start_time
    ) / cycle_time

    freq_error = abs(float(detected["frequency_hz"]) - true_freq)
    freq_accuracy = max(0.0, 1.0 - (freq_error / true_freq)) * 100.0

    rel_t = float(detected["start_time_sec"]) - true_start_time
    zeta = float(truth["damping_ratio"])
    omega_d = 2 * math.pi * true_freq
    sigma = (zeta * omega_d) / math.sqrt(1 - zeta**2)
    envelope = math.exp(-sigma * rel_t)
    equiv_calc_amp = float(detected["amplitude"]) / envelope
    true_amp = float(truth["amplitude"])
    amp_error = abs(equiv_calc_amp - true_amp)
    amp_accuracy = max(0.0, 1.0 - (amp_error / true_amp)) * 100.0

    det_damping = detected.get("damping")
    if det_damping is None or zeta == 0:
        damping_accuracy = None
    else:
        damping_error = abs(float(det_damping) - zeta)
        damping_accuracy = max(0.0, 1.0 - (damping_error / abs(zeta))) * 100.0

    return {
        "false_alarm": 0,
        "missed_detection": 0,
        "detection_latency_cycles": detection_latency,
        "frequency_accuracy_pct": freq_accuracy,
        "amplitude_accuracy_pct": amp_accuracy,
        "damping_accuracy_pct": damping_accuracy,
    }


def single_event_report(
    detected: Optional[Dict[str, float]],
    truth: Optional[Dict[str, float]],
) -> str:
    """Render one event's metrics"""
    r = single_event_metrics(detected, truth)
    lines = [
        "",
        "=" * 50,
        "   Oscillation Detection Performance Metrics   ",
        "=" * 50,
        "",
        "--- Binary Metrics ---",
        f"False Alarm      : {r['false_alarm']}",
        f"Missed Detection : {r['missed_detection']}",
        "",
        "--- Detailed Metrics ---",
    ]
    if r["detection_latency_cycles"] is None:
        lines += [
            "Detection Latency          : N/A",
            "Oscillation Frequency Acc  : N/A",
            "Oscillation Amplitude Acc  : N/A",
        ]
    else:
        lines += [
            f"Detection Latency          : {r['detection_latency_cycles']:.2f} cycles",
            f"Oscillation Frequency Acc  : {r['frequency_accuracy_pct']:.2f}%",
            f"Oscillation Amplitude Acc  : {r['amplitude_accuracy_pct']:.2f}%",
        ]
    return "\n".join(lines)


def match_and_score(
    detected_events: List[Dict[str, float]],
    truth_events: List[Dict[str, float]],
    match_tolerance_sec: float = 30.0,
) -> List[Dict[str, Any]]:
    """Match each truth event to the nearest unused detected event by start time.

    Unmatched truth -> missed detection; unmatched detected -> false alarm.
    """
    results: List[Dict[str, Any]] = []
    used: set = set()
    for tru in truth_events:
        best_i, best_dt = None, None
        for i, det in enumerate(detected_events):
            if i in used:
                continue
            dt = abs(float(det["start_time_sec"]) - float(tru["start_time_sec"]))
            if dt <= match_tolerance_sec and (best_dt is None or dt < best_dt):
                best_i, best_dt = i, dt
        det = detected_events[best_i] if best_i is not None else None
        if best_i is not None:
            used.add(best_i)
        res = single_event_metrics(det, tru)
        res["truth"] = tru
        res["detected"] = det
        results.append(res)
    for i, det in enumerate(detected_events):
        if i not in used:
            res = single_event_metrics(det, None)
            res["truth"] = None
            res["detected"] = det
            results.append(res)
    return results


def aggregate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summary across per-event results."""

    def vals(key):
        return [r[key] for r in results if r.get(key) is not None]

    def mean(x):
        return sum(x) / len(x) if x else None

    return {
        "n_events": len(results),
        "n_false_alarm": sum(r.get("false_alarm", 0) for r in results),
        "n_missed_detection": sum(r.get("missed_detection", 0) for r in results),
        "mean_detection_latency_cycles": mean(vals("detection_latency_cycles")),
        "mean_frequency_accuracy_pct": mean(vals("frequency_accuracy_pct")),
        "mean_amplitude_accuracy_pct": mean(vals("amplitude_accuracy_pct")),
        "mean_damping_accuracy_pct": mean(vals("damping_accuracy_pct")),
    }
