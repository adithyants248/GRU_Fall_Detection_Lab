"""Load saved GRU once and route probabilities plus raw motion to verification."""
import math
import os
import time
from uuid import uuid4

import numpy as np

from .model_schema import ArtifactPaths, FALL_THRESHOLD
from .preprocessing import ModelPreprocessor, TemporalBuffer
from .transition import TransitionEvidence
from src.core.fall_verification.post_fall import PostFallVerifier


class _SingleBatchGRU:
    def __init__(self, model):
        self.model = model
        self.input_shape, self.output_shape = model.input_shape, model.output_shape

    def predict(self, tensor, verbose=0):
        return self.model.predict_on_batch(tensor)


def load_gru(path):
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import keras
    model = keras.models.load_model(path, compile=False)
    if tuple(model.input_shape) != (None, 60, 20) or tuple(model.output_shape) != (None, 1):
        raise ValueError("GRU must accept (None,60,20) and return (None,1).")
    predictor = _SingleBatchGRU(model)
    predictor.predict(np.zeros((1, 60, 20), dtype=np.float32))
    return predictor


class GRUInference:
    def __init__(self, paths=None, *, model_loader=load_gru, verifier=None):
        self.paths = paths or ArtifactPaths()
        configured_threshold = float(self.paths.threshold.read_text().strip())
        if not math.isfinite(configured_threshold) or not 0 < configured_threshold < 1:
            raise ValueError("Saved fall threshold must be between zero and one.")
        self.threshold = configured_threshold
        self.preprocessor = ModelPreprocessor(self.paths)
        self.model = model_loader(self.paths.model)
        if tuple(self.model.input_shape) != (None, 60, 20) or tuple(self.model.output_shape) != (None, 1):
            raise ValueError("GRU must accept (None,60,20) and return (None,1).")
        # The verifier is retained only for compatibility with existing callers.
        # Immediate mode confirms directly from the GRU threshold.
        self.verifier = verifier or PostFallVerifier(threshold=self.threshold)
        self.confirmed_tracks = set()
        self.buffers = {}
        self.last_observed = {}
        self.last_seen = {}
        self.clocks = {}
        self.transitions = {}
        self.absent_tracks = set()
        self.buffer_resets = {}

    def update(self, track_id, keypoints=None, bbox=None, confidence=np.nan, timestamp=None,
               *, pose_rejected=False):
        source = "monotonic" if timestamp is None else "provided"
        now = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite.")
        previous = self.last_observed.get(track_id)
        if previous is not None and (now <= previous or source != self.clocks[track_id]):
            raise ValueError("Use strictly increasing timestamps from one clock per track.")
        buffer = self.buffers.setdefault(track_id, TemporalBuffer(self.preprocessor))
        transition = self.transitions.setdefault(track_id, TransitionEvidence())
        resets = self.buffer_resets.setdefault(track_id, dict(
            observation_gap=0, reacquisition=0, last_reason=None,
            discarded_rows=0, interval_seconds=None))
        transition_reset_reason = None
        if previous is not None and now - previous > self.verifier.config.max_observation_gap_seconds:
            resets.update(last_reason="observation_gap", discarded_rows=len(buffer.rows),
                          interval_seconds=now - previous)
            resets["observation_gap"] += 1
            buffer.reset()
            transition.reset()
            transition_reset_reason = "observation_gap"
        if keypoints is not None and len(keypoints) and track_id in self.absent_tracks:
            resets.update(last_reason="reacquisition", discarded_rows=len(buffer.rows),
                          interval_seconds=None if previous is None else now - previous)
            resets["reacquisition"] += 1
            buffer.reset()
            transition.reset()
            self.absent_tracks.discard(track_id)

        # A weak/clipped pose is not fed into the trained GRU tensor, but is not
        # treated as proof that the person disappeared. The raw verified pose path
        # remains fail-closed: no motion means no inactivity timer.
        if pose_rejected:
            raw, tensor = buffer.append()
        else:
            raw, tensor = buffer.append(keypoints, bbox, confidence)

        self.last_observed[track_id], self.clocks[track_id] = now, source
        if raw["person_detected"] == 1:
            self.last_seen[track_id] = now
        elif not pose_rejected:
            self.last_seen.setdefault(track_id, now)
            self.absent_tracks.add(track_id)

        probability = None
        inference_seconds = None
        if tensor is not None and raw["person_detected"] == 1:
            prediction_started = time.monotonic()
            probability = float(np.asarray(self.model.predict(tensor, verbose=0)).reshape(-1)[0])
            inference_seconds = time.monotonic() - prediction_started
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("GRU returned a non-finite or out-of-range probability.")

        # Do not collect transition evidence during the 60-frame GRU warmup.
        # Otherwise a posture change during startup can be reused as a fresh fall
        # candidate as soon as the first model probability becomes available.
        supported = transition.update(
            raw, now, tensor is not None and raw["person_detected"] == 1,
            max_gap_seconds=self.verifier.config.max_observation_gap_seconds,
        )
        motion_limits = self.verifier.config.motion_limits()
        quiet = all(
            np.isfinite(raw[name]) and abs(raw[name]) <= limit
            for name, limit in motion_limits.items()
        )

        # IMMEDIATE-CONFIRM MODE:
        # No transition gate, suspected state, settling period, or inactivity timer.
        # As soon as a valid GRU prediction reaches the configured threshold,
        # report CONFIRMED_FALL. The state stays confirmed until reset().
        event = None
        if track_id not in self.confirmed_tracks and probability is not None and probability >= self.threshold:
            self.confirmed_tracks.add(track_id)
            event_id = str(uuid4())
            event = {
                "type": "confirmed_fall",
                "event_id": event_id,
                "track_id": track_id,
                "timestamp": now,
                "fall_probability": probability,
            }
        else:
            event_id = None

        confirmed = track_id in self.confirmed_tracks
        decision = {
            "track_id": track_id,
            "state": "CONFIRMED_FALL" if confirmed else "NORMAL",
            "fall_probability": probability,
            "fall_threshold": self.threshold,
            "elapsed_seconds": 0.0,
            "candidate_elapsed_seconds": 0.0,
            "inactive_since": None,
            "fall_confirmed": confirmed,
            "reason": "probability_threshold" if event is not None else (
                "awaiting_reset" if confirmed else
                "prediction_unavailable" if probability is None else "normal"
            ),
            "event": event,
            "event_id": event["event_id"] if event is not None else None,
        }
        transition.diagnostics["quiet"] = bool(quiet)
        transition.diagnostics["reset_before_update"] = transition_reset_reason
        transition.diagnostics["buffer_resets"] = resets.copy()
        transition.diagnostics["candidate_allowed"] = bool(supported)
        transition.diagnostics["evidence_cleared_after_decision"] = (
            decision["state"] if decision["state"] != "NORMAL" else
            "movement_resumed" if decision["reason"] == "movement_resumed" else None
        )
        if decision["state"] != "NORMAL" or decision["reason"] == "movement_resumed":
            transition.reset()

        return {
            **decision, "features": raw, "buffer_frames": len(buffer.rows),
            "warmup": tensor is None, "temporal_ready": tensor is not None,
            "observation_interval_seconds": None if previous is None else now - previous,
            "inference_seconds": inference_seconds,
            "transition_supported": supported,
            "transition_diagnostics": transition.diagnostics,
            "person_detected": int(raw["person_detected"]),
        }

    def reset(self, track_id):
        self.buffers.pop(track_id, None)
        self.last_observed.pop(track_id, None)
        self.last_seen.pop(track_id, None)
        self.clocks.pop(track_id, None)
        self.transitions.pop(track_id, None)
        self.absent_tracks.discard(track_id)
        self.buffer_resets.pop(track_id, None)
        self.verifier.reset(track_id)
        self.confirmed_tracks.discard(track_id)

    def expire_absent(self, visible_ids, timestamp, stale_seconds=10.0):
        stale = [
            track for track, last in self.last_seen.items()
            if track not in visible_ids and timestamp - last > stale_seconds
        ]
        for track in stale:
            self.buffers.pop(track, None)
            self.last_observed.pop(track, None)
            self.last_seen.pop(track, None)
            self.clocks.pop(track, None)
            self.transitions.pop(track, None)
            self.absent_tracks.discard(track)
            self.buffer_resets.pop(track, None)
            self.verifier.reset(track)
            self.confirmed_tracks.discard(track)
        self.verifier.cleanup_stale_tracks(timestamp=timestamp, stale_seconds=stale_seconds)
        return stale
