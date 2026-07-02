"""OD Federate - subscribes to PMU frequency stream, publishes oscillation events."""

import json
import logging
import os
from datetime import datetime

import helics as h
import numpy as np
from oedisi.types.common import BrokerConfig
from oedisi.types.data_types import MeasurementArray

from . import metrics, prony
from .prony import FrequencyOscillationDetector

logger = logging.getLogger(__name__)
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)


N_MODES_MAX = 5
_STABLE_IDS = [
    "event_id",
    "n_voted_units",
    "n_modes_present",
    "start_time_sec",
    "reporting_time_sec",
]
for _i in range(N_MODES_MAX):
    _STABLE_IDS += [
        f"mode_{_i}_freq_hz",
        f"mode_{_i}_damping",
        f"mode_{_i}_amp",
        f"mode_{_i}_phase_deg",
    ]


class ODFederate:

    def __init__(
        self,
        federate_name,
        input_mapping,
        broker_config: BrokerConfig,
        sample_rate_hz: float = 10.0,
        detection_window_sec: float = 5.0,
        prony_window_sec: float = 90.0,
        prony_order: int = 10,
        trigger_threshold: float = 0.01,
        detection_threshold2: float = 0.01,
        detection_cooldown_sec: float = 50.0,
        event_clustering_window_sec: float = 2.0,
        ground_truth_json: str = "",
    ):
        self.sample_rate_hz = float(sample_rate_hz)
        self.detection_window_sec = float(detection_window_sec)
        self.prony_window_sec = float(prony_window_sec)
        self.prony_order = int(prony_order)
        self.trigger_threshold = float(trigger_threshold)
        self.detection_threshold2 = float(detection_threshold2)
        self.detection_cooldown_sec = float(detection_cooldown_sec)
        self.event_clustering_window_sec = float(event_clustering_window_sec)

        self.prony_samples = int(self.prony_window_sec * self.sample_rate_hz)
        self.detection_samples = int(self.detection_window_sec * self.sample_rate_hz)
        # Ring buffer holds the Prony window plus slack so an event's full
        # window is still resident for a couple of strides after it completes.
        self.buffer_samples = self.prony_samples + 2 * self.detection_samples

        self.buffer = None
        self.channel_names = None
        self.cursor = 0
        self.filled = 0
        self.samples_since_last_analysis = 0
        self.event_id_counter = 0
        self._last_payload_time = None
        self._first_payload_time = None
        # Detected-but-not-yet-published events waiting for their full Prony
        # window to stream in (publish-time Prony matches UTK's offline window).
        self._pending_events: list = []
        self._published_starts: list = []
        self._last_granted_time = None
        self._helics_finalized = False

        # Optional ground truth: with it, each published event is scored.
        self._ground_truth: list = []
        self._truth_used: set = set()
        gt = str(ground_truth_json or "").strip()
        if gt:
            try:
                if os.path.isfile(gt):
                    with open(gt) as f:
                        parsed = json.load(f)
                else:
                    parsed = json.loads(gt)
                if isinstance(parsed, list):
                    self._ground_truth = [
                        t
                        for t in parsed
                        if isinstance(t, dict)
                        and "start_time_sec" in t
                        and "frequency_hz" in t
                    ]
                logger.info(
                    f"Loaded {len(self._ground_truth)} ground-truth events; "
                    f"per-event metrics will be logged"
                )
            except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
                logger.warning(f"ground_truth_json not usable ({exc}); ignoring")

        self.detector = FrequencyOscillationDetector(
            sample_rate=self.sample_rate_hz,
            threshold1=self.trigger_threshold,
            threshold2=self.detection_threshold2,
            window_sec=self.detection_window_sec,
            voting_threshold=1,
            cooldown_sec=self.detection_cooldown_sec,
        )

        deltat = 1

        fedinfo = h.helicsCreateFederateInfo()
        h.helicsFederateInfoSetBroker(fedinfo, broker_config.broker_ip)
        h.helicsFederateInfoSetBrokerPort(fedinfo, broker_config.broker_port)
        fedinfo.core_name = federate_name
        fedinfo.core_type = h.HELICS_CORE_TYPE_ZMQ
        fedinfo.core_init = "--federates=1"
        h.helicsFederateInfoSetTimeProperty(
            fedinfo, h.helics_property_time_delta, deltat
        )

        self.vfed = h.helicsCreateValueFederate(federate_name, fedinfo)
        logger.info("Value federate created")

        self.sub_frequency = self.vfed.register_subscription(
            input_mapping["frequency"], "Hz"
        )
        logger.info(f"Subscribed to frequency: {input_mapping['frequency']}")

        self.pub_events = self.vfed.register_publication(
            "events", h.HELICS_DATA_TYPE_STRING, ""
        )
        logger.info("Registered events publication")

    def _ordered_buffer(self) -> np.ndarray:
        """Unroll ring buffer into chronological order; supports partial-fill."""
        if self.filled < self.buffer_samples:
            return self.buffer[: self.filled]
        start = self.cursor % self.buffer_samples
        return np.concatenate(
            (self.buffer[start:], self.buffer[:start]), axis=0
        )

    def run(self):
        logger.info(f"Federate connected: {datetime.now()}")
        logger.info("=" * 60)
        logger.info("OD FEDERATE")
        logger.info(f"  sample_rate_hz: {self.sample_rate_hz}")
        logger.info(f"  detection_window_sec: {self.detection_window_sec}")
        logger.info(f"  prony_window_sec: {self.prony_window_sec}")
        logger.info(f"  prony_order: {self.prony_order}")
        logger.info(f"  trigger_threshold (threshold1): {self.trigger_threshold}")
        logger.info(f"  detection_threshold2: {self.detection_threshold2}")
        logger.info(f"  detection_cooldown_sec: {self.detection_cooldown_sec}")
        logger.info(f"  prony_samples: {self.prony_samples}")
        logger.info(f"  detection_samples: {self.detection_samples}")
        logger.info("=" * 60)

        self.vfed.enter_executing_mode()
        granted_time = h.helicsFederateRequestTime(self.vfed, 1)
        self._last_granted_time = granted_time
        idle_steps = 0
        flushed_tail = False

        while granted_time < h.HELICS_TIME_MAXTIME:
            if self.sub_frequency.is_updated():
                idle_steps = 0
                payload = MeasurementArray.model_validate_json(
                    self.sub_frequency.string
                )
                values = np.asarray(payload.values, dtype=float)

                if self.buffer is None:
                    self.channel_names = list(payload.ids)
                    self.buffer = np.zeros(
                        (self.buffer_samples, len(values)), dtype=float
                    )
                    self._first_payload_time = payload.time
                    logger.info(
                        f"Initialized ring buffer: {self.buffer_samples} samples "
                        f"x {len(values)} channels (ids={self.channel_names})"
                    )

                self.buffer[self.cursor % self.buffer_samples] = values
                self.cursor += 1
                self.filled = min(self.filled + 1, self.buffer_samples)
                self.samples_since_last_analysis += 1
                self._last_payload_time = payload.time

                if (
                    self.filled >= self.detection_samples
                    and self.samples_since_last_analysis >= self.detection_samples
                ):
                    self._detect()
                self._publish_one(force=False)
            else:
                idle_steps += 1
                # Flush pending detection while the federate is still safely
                # in executing mode (well before MAXTIME teardown). Run once
                # after the upstream Player has clearly stopped emitting.
                if (
                    not flushed_tail
                    and idle_steps >= 3
                    and self.buffer is not None
                    and self.samples_since_last_analysis > 0
                    and self.filled >= self.detection_samples
                ):
                    try:
                        self._detect()
                    except Exception as exc:
                        logger.warning(f"[FLUSH] in-loop tail detect failed: {exc}")
                    flushed_tail = True
                # Stream is over: drain pending events one per grant so each
                # gets its own Recorder row (HELICS value subs are last-value).
                if self.buffer is not None and self._pending_events:
                    try:
                        self._publish_one(force=flushed_tail)
                    except Exception as exc:
                        logger.warning(f"[FLUSH] tail publish failed: {exc}")
                if (
                    self.buffer is not None
                    and idle_steps >= 10
                    and not self._pending_events
                ):
                    logger.info("[STOP] input stream idle after data; ending run")
                    break
                if self.buffer is not None and idle_steps >= 120:
                    logger.warning(
                        "[STOP] safety stop; "
                        f"{len(self._pending_events)} pending events dropped"
                    )
                    break

            granted_time = h.helicsFederateRequestTime(self.vfed, granted_time + 1)
            self._last_granted_time = granted_time

        if self._ground_truth:
            for i, tru in enumerate(self._ground_truth):
                if i not in self._truth_used:
                    logger.info(metrics.single_event_report(None, tru))

        self._helics_finalized = True
        self.stop()

    def _detect(self) -> int:
        ordered = self._ordered_buffer()
        buffer_offset = self.cursor - self.filled
        logger.info(
            f"[ANALYZE] cursor={self.cursor} "
            f"buffer_shape={ordered.shape} buffer_offset={buffer_offset}"
        )
        events = prony.analyze_buffer(
            ordered,
            self.sample_rate_hz,
            channel_names=self.channel_names,
            detection_window_sec=self.detection_window_sec,
            prony_window_sec=self.prony_window_sec,
            prony_order=self.prony_order,
            trigger_threshold=self.trigger_threshold,
            event_clustering_window_sec=self.event_clustering_window_sec,
            detector=self.detector,
            buffer_offset=buffer_offset,
        )
        self.samples_since_last_analysis = 0

        queued = 0
        for ev in events:
            start_sec = float(ev.get("oscillation_start_time_sec", 0.0))
            reporting_sec = float(ev.get("reporting_time_sec", start_sec))
            units = list(ev.get("voted_units", []))
            if any(
                abs(start_sec - s) <= self.event_clustering_window_sec
                for s in self._published_starts
            ):
                continue
            merged = False
            for p in self._pending_events:
                if abs(start_sec - p["start_sec"]) <= self.event_clustering_window_sec:
                    for u in units:
                        if u not in p["units"]:
                            p["units"].append(u)
                    p["start_sec"] = min(p["start_sec"], start_sec)
                    p["reporting_sec"] = min(p["reporting_sec"], reporting_sec)
                    merged = True
                    break
            if not merged:
                self._pending_events.append(
                    {
                        "start_sec": start_sec,
                        "reporting_sec": reporting_sec,
                        "units": units,
                    }
                )
                queued += 1
                logger.info(
                    f"[DETECT] queued event start={start_sec:.2f}s "
                    f"report={reporting_sec:.2f}s units={units}; Prony deferred "
                    f"until the {self.prony_window_sec:.0f}s window streams in"
                )
        return queued

    def _publish_one(self, force: bool = False) -> int:
        if not self._pending_events or self.buffer is None:
            return 0
        self._pending_events.sort(key=lambda p: p["start_sec"])
        pending = self._pending_events[0]
        start_idx_abs = int(round(pending["start_sec"] * self.sample_rate_hz))
        if not force and (self.cursor - start_idx_abs) < self.prony_samples:
            return 0
        self._pending_events.pop(0)

        buffer_offset = self.cursor - self.filled
        start_idx_local = start_idx_abs - buffer_offset
        if start_idx_local < 0:
            logger.warning(
                f"[EVENT] start of event at {pending['start_sec']:.2f}s evicted "
                f"from buffer; analyzing from oldest available sample"
            )
            start_idx_local = 0
        modes = prony.analyze_event_window(
            self._ordered_buffer(),
            self.sample_rate_hz,
            channel_names=self.channel_names,
            start_index_local=start_idx_local,
            voted_units=pending["units"],
            prony_window_sec=self.prony_window_sec,
            prony_order=self.prony_order,
        )

        self.event_id_counter += 1
        event_id = self.event_id_counter
        if len(modes) > N_MODES_MAX:
            logger.warning(
                f"[EVENT] event {event_id} has {len(modes)} modes; "
                f"truncating to {N_MODES_MAX}"
            )
            modes = modes[:N_MODES_MAX]

        values_out = [
            float(event_id),
            float(len(pending["units"])),
            float(len(modes)),
            float(pending["start_sec"]),
            float(pending["reporting_sec"]),
        ]
        for i in range(N_MODES_MAX):
            if i < len(modes):
                m = modes[i]
                values_out += [
                    float(m["frequency_hz"]),
                    float(m["damping_ratio"]),
                    float(m["amplitude"]),
                    float(m["phase_deg"]),
                ]
            else:
                values_out += [0.0, 0.0, 0.0, 0.0]

        event_time = self._resolve_event_time(
            pending["start_sec"], self._first_payload_time or self._last_payload_time
        )
        out = MeasurementArray(
            ids=_STABLE_IDS,
            values=values_out,
            time=event_time,
            units="mixed",
        )
        self.pub_events.publish(out.model_dump_json())
        self._published_starts.append(pending["start_sec"])
        window_sec = min(
            (self.cursor - start_idx_abs) / self.sample_rate_hz, self.prony_window_sec
        )
        logger.info(
            f"[EVENT] published event_id={event_id} start={pending['start_sec']:.2f}s "
            f"modes={len(modes)} voted_units={pending['units']} "
            f"prony_window={window_sec:.1f}s"
        )
        if self._ground_truth:
            detected = {
                "start_time_sec": pending["start_sec"],
                "reporting_time_sec": pending["reporting_sec"],
                "frequency_hz": modes[0]["frequency_hz"] if modes else 0.0,
                "amplitude": modes[0]["amplitude"] if modes else 0.0,
                "damping": modes[0]["damping_ratio"] if modes else None,
            }
            best_i, best_dt = None, None
            for i, tru in enumerate(self._ground_truth):
                if i in self._truth_used:
                    continue
                dt = abs(pending["start_sec"] - float(tru["start_time_sec"]))
                if dt <= 30.0 and (best_dt is None or dt < best_dt):
                    best_i, best_dt = i, dt
            if best_i is not None:
                self._truth_used.add(best_i)
                logger.info(
                    metrics.single_event_report(
                        detected, self._ground_truth[best_i]
                    )
                )
            else:
                logger.info(metrics.single_event_report(detected, None))
        return 1

    @staticmethod
    def _resolve_event_time(event_start_sec, payload_time):
        if event_start_sec is None:
            return payload_time
        if payload_time is None:
            return None
        try:
            anchor = datetime.fromisoformat(str(payload_time).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return payload_time
        try:
            from datetime import timedelta

            return (anchor + timedelta(seconds=float(event_start_sec))).isoformat()
        except (TypeError, ValueError):
            return payload_time

    def _flush_pending(self) -> int:
        # Once HELICS has reached terminal state, publishing into the federate
        if self._helics_finalized:
            return 0
        if self.buffer is None or self.filled < self.detection_samples:
            return 0
        if self.samples_since_last_analysis > 0:
            self._detect()
        published = 0
        while self._pending_events:
            published += self._publish_one(force=True)
        return published

    def stop(self):
        # Do NOT call _flush_pending here. By the time stop() runs, the federate
        # may already be at MAXTIME and any publish() corrupts HELICS state.
        # Tail flush is performed in run() while still safely in executing mode.
        self._helics_finalized = True
        try:
            h.helicsFederateDisconnect(self.vfed)
        except Exception as exc:
            logger.warning(f"[STOP] disconnect failed: {exc}")
        try:
            h.helicsFederateFree(self.vfed)
        except Exception as exc:
            logger.warning(f"[STOP] free failed: {exc}")
        try:
            h.helicsCloseLibrary()
        except Exception as exc:
            logger.warning(f"[STOP] close library failed: {exc}")
        logger.info(f"Federate disconnected: {datetime.now()}")

    def finalize(self):
        self.stop()


def run_simulator(broker_config: BrokerConfig):
    logger.info("Starting run_simulator")
    with open("static_inputs.json") as f:
        config = json.load(f)
        federate_name = config["name"]

    with open("input_mapping.json") as f:
        input_mapping = json.load(f)

    try:
        fed = ODFederate(
            federate_name,
            input_mapping,
            broker_config,
            sample_rate_hz=config.get("sample_rate_hz", 10.0),
            detection_window_sec=config.get("detection_window_sec", 5.0),
            prony_window_sec=config.get("prony_window_sec", 90.0),
            trigger_threshold=config.get("trigger_threshold", 0.01),
            detection_threshold2=config.get(
                "detection_threshold2", config.get("trigger_threshold", 0.01)
            ),
            detection_cooldown_sec=config.get("detection_cooldown_sec", 50.0),
            event_clustering_window_sec=config.get(
                "event_clustering_window_sec", 2.0
            ),
            ground_truth_json=config.get("ground_truth_json", ""),
        )
    except h.HelicsException as e:
        logger.error(f"Failed to create HELICS Value Federate: {str(e)}")
        return

    fed.run()
    logger.info("run_simulator complete")


if __name__ == "__main__":
    run_simulator(BrokerConfig(broker_ip="127.0.0.1"))
