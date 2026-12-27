"""Post-GRU decisions using model probability and raw observed motion."""
from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import time
from uuid import uuid4

from src.core.fall_detection.model_schema import FALL_THRESHOLD, FEATURE_NAMES


class FallState(str, Enum):
    NORMAL = "NORMAL"
    FALL_SUSPECTED = "FALL_SUSPECTED"
    CONFIRMED_FALL = "CONFIRMED_FALL"


@dataclass(frozen=True)
class PostFallConfig:
    inactivity_seconds: float = 3.0
    # Allow the physical fall/descent to finish before starting the stillness
    # clock. Motion after stillness has begun cancels the candidate immediately.
    transition_settle_seconds: float = 2.0
    max_observation_gap_seconds: float = 0.5
    body_movement_threshold: float = 15.0
    hip_vertical_velocity_threshold: float = 10.0
    hip_horizontal_velocity_threshold: float = 10.0
    torso_angle_change_threshold: float = 10.0
    aspect_ratio_change_threshold: float = 0.2

    def __post_init__(self):
        for name, value in vars(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")

    def motion_limits(self):
        return {
            "body_center_movement": self.body_movement_threshold,
            "hip_vertical_velocity": self.hip_vertical_velocity_threshold,
            "hip_horizontal_velocity": self.hip_horizontal_velocity_threshold,
            "torso_angle_change": self.torso_angle_change_threshold,
            "aspect_ratio_change": self.aspect_ratio_change_threshold,
        }


@dataclass
class _Track:
    timestamp: float
    clock_source: str
    state: FallState = FallState.NORMAL
    suspected_at: float = None
    inactive_since: float = None
    event_id: str = None


class PostFallVerifier:
    """Per-track fall state machine.

    A candidate requires a valid GRU probability and causal transition evidence.
    Movement on and shortly after the triggering frame is treated as the ongoing
    descent/impact, not inactivity. The stillness clock starts on the first quiet
    observed frame. Movement after that point, or missing observations/gaps,
    cancels the candidate. Confirmation is latched until explicit reset.
    """

    def __init__(self, config=None, *, threshold_path=None, threshold=None):
        self.config = config or PostFallConfig()
        saved = FALL_THRESHOLD
        if threshold_path is not None:
            saved = float(Path(threshold_path).read_text(encoding="utf-8").strip())
        self.threshold = saved if threshold is None else float(threshold)
        if not math.isfinite(self.threshold) or not 0 < self.threshold < 1:
            raise ValueError("Fall threshold must be finite and between zero and one.")
        self._tracks = {}

    def update_vector(self, track_id, fall_probability, feature_vector, timestamp=None):
        if len(feature_vector) != len(FEATURE_NAMES):
            raise ValueError("Expected one unscaled 20-feature vector in training order.")
        return self.update(track_id, fall_probability, dict(zip(FEATURE_NAMES, feature_vector)), timestamp)

    def update(self, track_id, fall_probability, features, timestamp=None, *, candidate_allowed=True):
        source = "monotonic" if timestamp is None else "provided"
        now = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite.")
        if fall_probability is not None:
            fall_probability = float(fall_probability)
            if not math.isfinite(fall_probability) or not 0 <= fall_probability <= 1:
                raise ValueError("fall_probability must be finite and in [0, 1].")

        track = self._tracks.get(track_id)
        if track is not None:
            if track.clock_source != source:
                raise ValueError("Cannot mix clocks within a track; reset first.")
            if now <= track.timestamp:
                raise ValueError("Timestamps must strictly increase for each track.")
        gap = track is not None and now - track.timestamp > self.config.max_observation_gap_seconds
        if track is None:
            track = _Track(now, source)
            self._tracks[track_id] = track
        track.timestamp = now

        limits = self.config.motion_limits()
        motion = {name: features.get(name) for name in limits}
        observed = features.get("person_detected") == 1 and all(
            value is not None and math.isfinite(value) for value in motion.values()
        )
        moving = observed and any(abs(motion[name]) > limit for name, limit in limits.items())
        event = None
        reason = "normal"

        if track.state == FallState.CONFIRMED_FALL:
            reason = "awaiting_reset"
        elif gap or not observed:
            track.state = FallState.NORMAL
            track.suspected_at = None
            track.inactive_since = None
            reason = "observation_gap" if gap else "missing_motion"
        elif track.state == FallState.FALL_SUSPECTED:
            if moving and track.inactive_since is not None:
                track.state = FallState.NORMAL
                track.suspected_at = None
                track.inactive_since = None
                reason = "movement_resumed"
            elif moving:
                if now - track.suspected_at > self.config.transition_settle_seconds:
                    track.state = FallState.NORMAL
                    track.suspected_at = None
                    track.inactive_since = None
                    reason = "transition_did_not_settle"
                else:
                    reason = "fall_transition_in_progress"
            else:
                if track.inactive_since is None:
                    track.inactive_since = now
                if now - track.inactive_since >= self.config.inactivity_seconds:
                    track.state = FallState.CONFIRMED_FALL
                    track.event_id = str(uuid4())
                    event = {
                        "type": "confirmed_fall", "event_id": track.event_id,
                        "track_id": track_id, "timestamp": now,
                        "suspected_at": track.suspected_at,
                        "inactive_since": track.inactive_since,
                        "fall_probability": fall_probability,
                    }
                    reason = "prolonged_inactivity"
                else:
                    reason = "observing_inactivity"
        elif fall_probability is None:
            reason = "prediction_unavailable"
        elif fall_probability >= self.threshold and candidate_allowed:
            track.state = FallState.FALL_SUSPECTED
            track.suspected_at = now
            track.inactive_since = None if moving else now
            reason = "probability_threshold"
        elif fall_probability >= self.threshold:
            reason = "waiting_for_transition"

        stillness_elapsed = (
            0.0 if track.inactive_since is None else now - track.inactive_since
        )
        return {
            "track_id": track_id, "state": track.state.value,
            "fall_probability": fall_probability, "fall_threshold": self.threshold,
            "elapsed_seconds": stillness_elapsed,
            "candidate_elapsed_seconds": (
                0.0 if track.suspected_at is None else now - track.suspected_at
            ),
            "inactive_since": track.inactive_since,
            "fall_confirmed": track.state == FallState.CONFIRMED_FALL,
            "reason": reason, "event": event, "event_id": track.event_id,
        }

    def reset(self, track_id):
        self._tracks.pop(track_id, None)

    def cleanup_stale_tracks(self, timestamp=None, stale_seconds=10.0):
        if not math.isfinite(stale_seconds) or stale_seconds <= 0:
            raise ValueError("stale_seconds must be finite and positive.")
        source = "monotonic" if timestamp is None else "provided"
        now = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite.")
        stale = [
            key for key, track in self._tracks.items()
            if track.clock_source == source
            and track.state != FallState.CONFIRMED_FALL
            and now - track.timestamp > stale_seconds
        ]
        for key in stale:
            self.reset(key)
        return stale
