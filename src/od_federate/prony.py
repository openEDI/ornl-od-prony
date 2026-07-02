from __future__ import annotations

import cmath
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import signal


logger = logging.getLogger(__name__)


@dataclass
class OscillationEvent:
    """Detected oscillation event with timing, index, and voted unit metadata."""

    event_id: int
    start_time: Any
    oscillation_start_index: int
    reporting_time: Any
    reporting_index: int
    voted_units: List[str]
    status: str


class FrequencyOscillationDetector:
    """Detect frequency oscillation events using the original voting state-machine logic."""

    def __init__(
        self,
        *,
        sample_rate: float = 10.0,
        threshold1: float = 0.01,
        threshold2: float = 0.01,
        window_sec: float = 5.0,
        voting_threshold: int = 1,
        cooldown_sec: float = 50.0,
    ) -> None:
        self.fs = float(sample_rate)
        self.g_fThreshHoldCOAD = float(threshold1)
        self.g_fThreshHoldOsci = float(threshold2)
        self.g_nOsciMaxPrd = int(float(window_sec) * self.fs)
        self.VotedFDRCountThreshold = int(voting_threshold)
        self.g_nPostOsciLen = int(float(cooldown_sec) * self.fs)
        self.Step1LookBackPts = int(3.0 * self.fs)
        self.TrigCountThreshold = 3
        self._last_confirmed_abs_idx: Dict[str, int] = {}

    def detect(
        self,
        *,
        display_times: Sequence[Any],
        signals: Mapping[str, np.ndarray],
    ) -> List[OscillationEvent]:
        """Detect oscillation events across all configured signal channels."""

        global_votes: Dict[int, List[str]] = {}
        global_report_indices: Dict[int, List[int]] = {}

        for unit_name, buffer_data in signals.items():
            votes = self._detect_single_unit_state_machine(buffer_data)
            for time_idx, report_idx in votes:
                global_votes.setdefault(time_idx, []).append(unit_name)
                global_report_indices.setdefault(time_idx, []).append(report_idx)

        return self._aggregate_votes(
            global_votes, global_report_indices, display_times
        )

    def _detect_single_unit_state_machine(
        self,
        buffer: np.ndarray,
        unit_name: Optional[str] = None,
        buffer_offset: int = 0,
    ) -> List[Tuple[int, int]]:
        """Run the two-step oscillation trigger state machine for one signal."""

        votes: List[Tuple[int, int]] = []
        n = len(buffer)

        m_bAngOverTh = False
        m_nTrigCount = 0
        m_nOscilPnt = 0
        m_fPeakMax = -9999.0
        m_fPeakMin = 9999.0
        if unit_name is not None and unit_name in self._last_confirmed_abs_idx:
            last_confirmed_idx = self._last_confirmed_abs_idx[unit_name] - buffer_offset
        else:
            last_confirmed_idx = -999999999

        current_ptr = self.Step1LookBackPts
        while current_ptr < n:
            if current_ptr - last_confirmed_idx < self.g_nPostOsciLen:
                current_ptr += 1
                continue

            if not m_bAngOverTh:
                prev_idx = current_ptr - self.Step1LookBackPts
                fTemp = abs(buffer[current_ptr] - buffer[prev_idx])

                if fTemp > self.g_fThreshHoldCOAD:
                    m_nTrigCount += 1
                else:
                    m_nTrigCount = 0

                if m_nTrigCount >= self.TrigCountThreshold:
                    m_bAngOverTh = True
                    m_nTrigCount = 0
                    m_nOscilPnt = current_ptr
                    m_fPeakMax = buffer[current_ptr]
                    m_fPeakMin = buffer[current_ptr]
            else:
                iTimeDiff = current_ptr - m_nOscilPnt

                if iTimeDiff <= self.g_nOsciMaxPrd:
                    val = buffer[current_ptr]
                    if val > m_fPeakMax:
                        m_fPeakMax = val
                    if val < m_fPeakMin:
                        m_fPeakMin = val

                    max_min_diff = m_fPeakMax - m_fPeakMin
                    if max_min_diff >= self.g_fThreshHoldOsci:
                        votes.append((m_nOscilPnt, current_ptr))
                        last_confirmed_idx = current_ptr
                        if unit_name is not None:
                            self._last_confirmed_abs_idx[unit_name] = (
                                current_ptr + buffer_offset
                            )
                        m_bAngOverTh = False
                else:
                    m_bAngOverTh = False

            current_ptr += 1

        return votes

    def _aggregate_votes(
        self,
        global_votes: Mapping[int, List[str]],
        global_report_indices: Mapping[int, List[int]],
        display_times: Sequence[Any],
        cluster_window_sec: float = 2.0,
        buffer_offset: int = 0,
    ) -> List[OscillationEvent]:
        """Cluster unit-level votes into confirmed multi-unit oscillation events."""

        events: List[OscillationEvent] = []
        if not global_votes:
            return events

        sorted_indices = sorted(global_votes.keys())
        cluster_window = int(cluster_window_sec * self.fs)
        current_cluster: Dict[str, Any] = {
            "indices": [],
            "units": set(),
            "report_indices": [],
        }

        for idx in sorted_indices:
            if not current_cluster["indices"]:
                current_cluster["indices"].append(idx)
                current_cluster["units"].update(global_votes[idx])
                current_cluster["report_indices"].extend(global_report_indices[idx])
                continue

            if idx - current_cluster["indices"][-1] <= cluster_window:
                current_cluster["indices"].append(idx)
                current_cluster["units"].update(global_votes[idx])
                current_cluster["report_indices"].extend(global_report_indices[idx])
            else:
                self._check_and_add_event(
                    events, current_cluster, display_times, buffer_offset
                )
                current_cluster = {
                    "indices": [idx],
                    "units": set(global_votes[idx]),
                    "report_indices": list(global_report_indices[idx]),
                }

        self._check_and_add_event(
            events, current_cluster, display_times, buffer_offset
        )
        return events

    def _check_and_add_event(
        self,
        events: List[OscillationEvent],
        cluster: Mapping[str, Any],
        display_times: Sequence[Any],
        buffer_offset: int = 0,
    ) -> None:
        """Append a confirmed event when a vote cluster meets the voting threshold.

        Indices/times stored on the event are ABSOLUTE (translated via
        buffer_offset). display_times indexing uses LOCAL indices because
        display_times itself is window-relative.
        """

        unique_units_count = len(cluster["units"])
        if unique_units_count < self.VotedFDRCountThreshold:
            return

        first_idx_local = int(cluster["indices"][0])
        sorted_report_indices = sorted(int(x) for x in cluster["report_indices"])
        trigger_idx = self.VotedFDRCountThreshold - 1
        first_report_idx_local = int(sorted_report_indices[trigger_idx])

        first_idx_abs = first_idx_local + buffer_offset
        first_report_idx_abs = first_report_idx_local + buffer_offset

        start_time_local = display_times[first_idx_local]
        reporting_time_local = display_times[first_report_idx_local]
        if isinstance(start_time_local, (int, float)) and not isinstance(
            start_time_local, bool
        ):
            start_time_abs: Any = float(start_time_local) + (
                buffer_offset / self.fs
            )
            reporting_time_abs: Any = float(reporting_time_local) + (
                buffer_offset / self.fs
            )
        else:
            start_time_abs = start_time_local
            reporting_time_abs = reporting_time_local

        events.append(
            OscillationEvent(
                event_id=len(events) + 1,
                start_time=start_time_abs,
                oscillation_start_index=first_idx_abs,
                reporting_time=reporting_time_abs,
                reporting_index=first_report_idx_abs,
                voted_units=sorted(str(x) for x in cluster["units"]),
                status="Oscillation Confirmed",
            )
        )


class PronyKeyValueAnalyzer:
    """Calculate oscillation frequency, damping, amplitude, and phase using Prony analysis."""

    def __init__(
        self,
        *,
        sample_rate: float = 10.0,
        window_sec: float = 90.0,
        prony_order: int = 60,
        highpass_filter_cutoff: float = 0.05,
        prony_amplitude_threshold_ratio: float = 0.3,
    ) -> None:
        self.fs = float(sample_rate)
        self.window_sec = float(window_sec)
        self.window_points = int(self.window_sec * self.fs)
        self.prony_order = int(prony_order)
        self.highpass_filter_cutoff = float(highpass_filter_cutoff)
        self.prony_amplitude_threshold_ratio = float(prony_amplitude_threshold_ratio)

    def analyze_event(
        self,
        *,
        event: OscillationEvent,
        display_times: Sequence[Any],
        signals: Mapping[str, np.ndarray],
        buffer_offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Run Prony analysis for the voted units in a detected oscillation event.

        event.oscillation_start_index is ABSOLUTE; signals/display_times are
        LOCAL to the current window. Translate via buffer_offset before slicing.
        """

        results: List[Dict[str, Any]] = []
        start_idx_abs = int(event.oscillation_start_index)
        start_idx_local = start_idx_abs - int(buffer_offset)
        if start_idx_local < 0:
            start_idx_local = 0
        end_idx_local = min(start_idx_local + self.window_points, len(display_times))

        if end_idx_local <= start_idx_local:
            raise ValueError(
                f"Analysis window [{start_idx_local}:{end_idx_local}] is invalid or empty."
            )

        for unit_name in event.voted_units:
            if unit_name not in signals:
                results.append(
                    {
                        "unit_name": unit_name,
                        "start_time": display_times[start_idx_local],
                        "start_index": start_idx_abs,
                        "end_index": end_idx_local + int(buffer_offset),
                        "status": "Error: voted unit not found in input signals",
                        "modes": [],
                    }
                )
                continue

            segment = signals[unit_name][start_idx_local:end_idx_local]
            try:
                modes_list = self._compute_prony(
                    signal_data=segment,
                    fs=self.fs,
                    order=self.prony_order,
                    hp_filter_cutoff=self.highpass_filter_cutoff,
                    prony_amp_threshold_ratio=self.prony_amplitude_threshold_ratio,
                )
                if modes_list:
                    modes = [
                        {
                            "frequency_hz": round(float(mode["freq"]), 4),
                            "amplitude": round(float(mode["amp"]), 5),
                            "damping_ratio": round(float(mode["damping"]), 4),
                            "phase_deg": round(float(mode["phase"]), 2),
                        }
                        for mode in modes_list
                    ]
                    status = "Success"
                else:
                    modes = []
                    status = "No Mode Found"
            except Exception as exc:
                modes = []
                status = f"Error: {exc}"

            results.append(
                {
                    "unit_name": unit_name,
                    "start_time": display_times[start_idx_local],
                    "start_index": start_idx_abs,
                    "end_index": end_idx_local + int(buffer_offset),
                    "status": status,
                    "modes": modes,
                }
            )

        return results

    def _highpass_detrend(
        self,
        data: np.ndarray,
        fs: float,
        cutoff_hz: float = 0.1,
        highpass_filter_order: int = 4,
    ) -> np.ndarray:
        """Remove low-frequency trend using a high-pass Butterworth filter."""

        if len(data) < 3 * highpass_filter_order:
            raise ValueError(
                f"Data length ({len(data)}) is too short for highpass filter order {highpass_filter_order}."
            )

        nyq = 0.5 * fs
        normal_cutoff = cutoff_hz / nyq
        if normal_cutoff >= 1.0 or normal_cutoff <= 0.0:
            raise ValueError(f"Invalid cutoff frequency: {cutoff_hz} Hz (Nyquist: {nyq} Hz).")

        b, a = signal.butter(
            N=highpass_filter_order, Wn=normal_cutoff, btype="highpass", analog=False
        )
        data_centered = data - np.mean(data)
        return signal.lfilter(b, a, data_centered)

    def _compute_prony(
        self,
        *,
        signal_data: np.ndarray,
        fs: float,
        order: int,
        hp_filter_cutoff: float,
        prony_amp_threshold_ratio: float,
    ) -> Optional[List[Dict[str, float]]]:
        """Compute selected Prony modes for one signal segment."""

        clean_data = np.asarray(signal_data, dtype=float)
        clean_data = clean_data[np.isfinite(clean_data)]
        n = len(clean_data)
        if n <= 2 * order:
            return None

        try:
            y = self._highpass_detrend(
                clean_data, fs, cutoff_hz=hp_filter_cutoff, highpass_filter_order=4
            )
        except Exception:
            y = signal.detrend(clean_data, type="linear")

        x_mat = []
        y_target = []
        for i in range(order, n):
            x_mat.append(y[i - order : i][::-1])
            y_target.append(y[i])

        x_mat_arr = np.asarray(x_mat)
        y_target_arr = np.asarray(y_target)

        try:
            coeffs, _, _, _ = np.linalg.lstsq(x_mat_arr, y_target_arr, rcond=None)
        except np.linalg.LinAlgError:
            return None

        poly_coeffs = np.concatenate(([1.0], -coeffs))
        roots = np.roots(poly_coeffs)

        vander = np.zeros((n, order), dtype=complex)
        for k in range(order):
            vander[:, k] = np.power(roots[k], np.arange(n))

        try:
            residues, _, _, _ = np.linalg.lstsq(vander, y, rcond=None)
        except np.linalg.LinAlgError:
            return None

        modes: List[Dict[str, float]] = []
        for i, root in enumerate(roots):
            if abs(root) < 1e-6:
                continue

            eigenvalue = cmath.log(root) * fs
            sigma = eigenvalue.real
            omega = eigenvalue.imag
            if omega < 0:
                continue

            freq_hz = omega / (2 * np.pi)
            denom = np.sqrt(sigma**2 + omega**2)
            damping = -sigma / denom if denom != 0 else 0.0
            amplitude = 2 * np.abs(residues[i])
            phase_deg = np.degrees(np.angle(residues[i]))

            if (hp_filter_cutoff * 1.9) < freq_hz < (fs / 2) and amplitude > 1e-5:
                modes.append(
                    {
                        "freq": float(freq_hz),
                        "damping": float(damping),
                        "amp": float(amplitude),
                        "phase": float(phase_deg),
                    }
                )

        if not modes:
            return []

        modes.sort(key=lambda x: x["amp"], reverse=True)
        dominant_amp = modes[0]["amp"]
        threshold = prony_amp_threshold_ratio * dominant_amp
        return [mode for mode in modes if mode["amp"] > threshold]


def analyze_buffer(
    buffer: np.ndarray,
    sample_rate: float,
    channel_names: Optional[List[str]] = None,
    detection_window_sec: float = 5.0,
    prony_window_sec: float = 90.0,
    prony_order: int = 60,
    trigger_threshold: float = 0.01,
    event_clustering_window_sec: float = 2.0,
    detection_threshold2: float = 0.01,
    cooldown_sec: float = 50.0,
    voting_threshold: int = 1,
    highpass_filter_cutoff: float = 0.05,
    prony_amplitude_threshold_ratio: float = 0.3,
    detector: Optional[FrequencyOscillationDetector] = None,
    buffer_offset: int = 0,
) -> List[Dict[str, Any]]:
    """Run detection + Prony over a ring-buffer view. Returns events as plain dicts."""

    arr = np.asarray(buffer, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_samples, n_channels = arr.shape

    if channel_names is None:
        channel_names = [f"ch_{i}" for i in range(n_channels)]

    signals_map: Dict[str, np.ndarray] = {
        channel_names[i]: arr[:, i] for i in range(n_channels)
    }
    display_times: List[float] = [i / float(sample_rate) for i in range(n_samples)]

    if detector is None:
        detector = FrequencyOscillationDetector(
            sample_rate=sample_rate,
            threshold1=trigger_threshold,
            threshold2=detection_threshold2,
            window_sec=detection_window_sec,
            voting_threshold=voting_threshold,
            cooldown_sec=cooldown_sec,
        )
    analyzer = PronyKeyValueAnalyzer(
        sample_rate=sample_rate,
        window_sec=prony_window_sec,
        prony_order=prony_order,
        highpass_filter_cutoff=highpass_filter_cutoff,
        prony_amplitude_threshold_ratio=prony_amplitude_threshold_ratio,
    )

    events = detector._aggregate_votes(
        *_collect_votes(detector, signals_map, buffer_offset=buffer_offset),
        display_times=display_times,
        cluster_window_sec=event_clustering_window_sec,
        buffer_offset=buffer_offset,
    )

    out: List[Dict[str, Any]] = []
    for ev in events:
        prony_results = analyzer.analyze_event(
            event=ev,
            display_times=display_times,
            signals=signals_map,
            buffer_offset=buffer_offset,
        )
        modes: List[Dict[str, float]] = []
        for unit_result in prony_results:
            for mode in unit_result.get("modes", []):
                modes.append(
                    {
                        "frequency_hz": float(mode["frequency_hz"]),
                        "damping_ratio": float(mode["damping_ratio"]),
                        "amplitude": float(mode["amplitude"]),
                        "phase_deg": float(mode["phase_deg"]),
                    }
                )

        # Rank so mode_0 is the sustained dominant mode (lightly damped), not a
        # heavily-damped transient: amplitude discounted by (1 + 10*|damping_ratio|).
        modes.sort(
            key=lambda m: m["amplitude"] / (1.0 + 10.0 * abs(m["damping_ratio"])),
            reverse=True,
        )

        out.append(
            {
                "event_id": ev.event_id,
                "oscillation_start_time_sec": float(ev.start_time),
                "reporting_time_sec": float(ev.reporting_time),
                "voted_units": list(ev.voted_units),
                "modes": modes,
            }
        )

    return out


def analyze_event_window(
    buffer: np.ndarray,
    sample_rate: float,
    channel_names: Optional[List[str]],
    start_index_local: int,
    voted_units: List[str],
    prony_window_sec: float = 90.0,
    prony_order: int = 10,
    highpass_filter_cutoff: float = 0.05,
    prony_amplitude_threshold_ratio: float = 0.3,
) -> List[Dict[str, float]]:
    """Prony over one event's window in a chronological buffer; returns ranked modes."""

    arr = np.asarray(buffer, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_samples, n_channels = arr.shape
    if channel_names is None:
        channel_names = [f"ch_{i}" for i in range(n_channels)]
    signals = {channel_names[i]: arr[:, i] for i in range(n_channels)}

    analyzer = PronyKeyValueAnalyzer(
        sample_rate=sample_rate,
        window_sec=prony_window_sec,
        prony_order=prony_order,
        highpass_filter_cutoff=highpass_filter_cutoff,
        prony_amplitude_threshold_ratio=prony_amplitude_threshold_ratio,
    )
    start = max(int(start_index_local), 0)
    end = min(start + analyzer.window_points, n_samples)

    modes: List[Dict[str, float]] = []
    if end <= start:
        return modes
    for unit in voted_units:
        if unit not in signals:
            continue
        try:
            got = analyzer._compute_prony(
                signal_data=signals[unit][start:end],
                fs=float(sample_rate),
                order=int(prony_order),
                hp_filter_cutoff=highpass_filter_cutoff,
                prony_amp_threshold_ratio=prony_amplitude_threshold_ratio,
            )
        except Exception:
            got = None
        for mode in got or []:
            modes.append(
                {
                    "frequency_hz": round(float(mode["freq"]), 4),
                    "damping_ratio": round(float(mode["damping"]), 4),
                    "amplitude": round(float(mode["amp"]), 5),
                    "phase_deg": round(float(mode["phase"]), 2),
                }
            )

    modes.sort(
        key=lambda m: m["amplitude"] / (1.0 + 10.0 * abs(m["damping_ratio"])),
        reverse=True,
    )
    return modes


def _collect_votes(
    detector: FrequencyOscillationDetector,
    signals_map: Mapping[str, np.ndarray],
    buffer_offset: int = 0,
) -> Tuple[Dict[int, List[str]], Dict[int, List[int]]]:
    global_votes: Dict[int, List[str]] = {}
    global_report_indices: Dict[int, List[int]] = {}
    for unit_name, buffer_data in signals_map.items():
        votes = detector._detect_single_unit_state_machine(
            buffer_data, unit_name=unit_name, buffer_offset=buffer_offset
        )
        for time_idx, report_idx in votes:
            global_votes.setdefault(time_idx, []).append(unit_name)
            global_report_indices.setdefault(time_idx, []).append(report_idx)
    return global_votes, global_report_indices
