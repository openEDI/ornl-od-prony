import json
import math
import os
import sys

from od_federate import metrics

FS = 500.0  # mock data sample rate (Hz)

TRUE_START_IDX = [15000, 65000, 115000, 165000, 215000]
CALC_START_IDX = [15005, 65011, 115004, 165007, 215017]
REPORTING_IDX = [15010, 65028, 115006, 165015, 215048]
TRUE_FREQ = [20.0, 7.0, 38.0, 13.0, 4.0]
TRUE_AMP = [0.03, 0.03, 0.03, 0.03, 0.03]
TRUE_ZETA = [0.0007, 0.008, 0.0003, 0.002, -0.003]
DET_AMP = [
    0.03,
    0.03,
    0.03,
    0.03,
    0.03006,
]  # only Event 5's calculated amp is documented

EXPECTED_LATENCY = [0.40, 0.392, 0.456, 0.39, 0.384]


def _truth(i):
    return {
        "start_time_sec": TRUE_START_IDX[i] / FS,
        "frequency_hz": TRUE_FREQ[i],
        "amplitude": TRUE_AMP[i],
        "damping_ratio": TRUE_ZETA[i],
    }


def _detected(i, det_zeta=None):
    return {
        "start_time_sec": CALC_START_IDX[i] / FS,
        "reporting_time_sec": REPORTING_IDX[i] / FS,
        "frequency_hz": TRUE_FREQ[i],  # perfect freq recovery (clean mock)
        "amplitude": DET_AMP[i],
        "damping": TRUE_ZETA[i] if det_zeta is None else det_zeta,
    }


def test_all_five_events():
    for i in range(5):
        r = metrics.single_event_metrics(_detected(i), _truth(i))
        assert r["false_alarm"] == 0 and r["missed_detection"] == 0
        assert math.isclose(
            r["detection_latency_cycles"], EXPECTED_LATENCY[i], abs_tol=1e-6
        ), f"event {i} latency {r['detection_latency_cycles']} != {EXPECTED_LATENCY[i]}"
        assert math.isclose(r["frequency_accuracy_pct"], 100.0, abs_tol=1e-9)
        assert math.isclose(r["damping_accuracy_pct"], 100.0, abs_tol=1e-9)
        assert r["amplitude_accuracy_pct"] >= 99.0


def test_event5_golden():
    """The one fully-specified reference case: latency 0.38 cyc, freq 100%, amp 99.94%."""
    r = metrics.single_event_metrics(_detected(4), _truth(4))
    assert math.isclose(r["detection_latency_cycles"], 0.384, abs_tol=1e-6)
    assert math.isclose(r["frequency_accuracy_pct"], 100.0, abs_tol=1e-9)
    assert math.isclose(r["amplitude_accuracy_pct"], 99.94, abs_tol=0.05)


def test_damping_accuracy_offset():
    """A 10% damping error must score 90% (formula check)."""
    r = metrics.single_event_metrics(
        _detected(0, det_zeta=TRUE_ZETA[0] * 1.10), _truth(0)
    )
    assert math.isclose(r["damping_accuracy_pct"], 90.0, abs_tol=1e-6)


def test_false_alarm_and_missed():
    fa = metrics.single_event_metrics(_detected(0), None)
    assert fa["false_alarm"] == 1 and fa["missed_detection"] == 0
    assert fa["damping_accuracy_pct"] is None
    md = metrics.single_event_metrics(None, _truth(0))
    assert md["missed_detection"] == 1 and md["false_alarm"] == 0


def test_match_and_aggregate():
    detected = [_detected(i) for i in range(5)]
    truth = [_truth(i) for i in range(5)]
    results = metrics.match_and_score(detected, truth)
    assert len(results) == 5
    agg = metrics.aggregate(results)
    assert agg["n_events"] == 5
    assert agg["n_false_alarm"] == 0 and agg["n_missed_detection"] == 0
    assert math.isclose(agg["mean_frequency_accuracy_pct"], 100.0, abs_tol=1e-9)
    assert math.isclose(agg["mean_damping_accuracy_pct"], 100.0, abs_tol=1e-9)


def test_ground_truth_file_matches_deck():
    """Cross-check the shipped ground truth against the deck's event table."""
    gt_path = os.path.join(os.path.dirname(__file__), "ground_truth_mock500.json")
    gt = json.load(open(gt_path, encoding="utf-8"))
    assert len(gt) == 5
    for i, ev in enumerate(gt):
        assert math.isclose(ev["start_time_sec"], TRUE_START_IDX[i] / FS, abs_tol=1e-6)
        assert math.isclose(ev["frequency_hz"], TRUE_FREQ[i], abs_tol=1e-9)
        assert math.isclose(ev["damping_ratio"], TRUE_ZETA[i], abs_tol=1e-9)


def test_single_event_report_matches_utk_output():

    expected = "\n".join(
        [
            "",
            "=" * 50,
            "   Oscillation Detection Performance Metrics   ",
            "=" * 50,
            "",
            "--- Binary Metrics ---",
            "False Alarm      : 0",
            "Missed Detection : 0",
            "",
            "--- Detailed Metrics ---",
            "Detection Latency          : 0.38 cycles",
            "Oscillation Frequency Acc  : 100.00%",
            "Oscillation Amplitude Acc  : 99.94%",
        ]
    )
    assert metrics.single_event_report(_detected(4), _truth(4)) == expected


def test_single_event_report_na_branches():

    fa = metrics.single_event_report(_detected(4), None)
    assert "False Alarm      : 1" in fa
    assert "Detection Latency          : N/A" in fa
    md = metrics.single_event_report(None, _truth(0))
    assert "Missed Detection : 1" in md
    assert "Oscillation Amplitude Acc  : N/A" in md
    assert "Oscillation Damping Acc" not in md


if __name__ == "__main__":
    fns = [
        v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)
    ]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} tests passed")
    sys.exit(0 if passed == len(fns) else 1)
