"""Regression tests for the live fall-confirmation handoff."""
from unittest.mock import Mock

import numpy as np

from src.core.fall_detection.gru_inference import GRUInference
from src.core.fall_verification.post_fall import PostFallVerifier
from test_gru_preprocessing import pose


def _pipeline():
    model = Mock(input_shape=(None, 60, 20), output_shape=(None, 1))
    model.predict.return_value = [[0.99]]
    return GRUInference(model_loader=lambda _: model)


def test_fall_transition_can_start_suspicion_on_moving_frame():
    p = _pipeline()
    for i in range(60):
        result = p.update(1, pose(), (20, 20, 100, 220), 0.9, i / 30)
    assert result["temporal_ready"]

    result = p.update(1, pose(y=70), (20, 70, 150, 220), 0.9, 60 / 30)
    assert result["transition_supported"]
    assert result["state"] == "FALL_SUSPECTED"
    assert result["transition_diagnostics"]["candidate_allowed"]


def test_custom_threshold_is_used_by_verifier():
    verifier = PostFallVerifier(threshold=0.20)
    features = {name: 0.0 for name in verifier.config.motion_limits()}
    features["person_detected"] = 1
    result = verifier.update(1, 0.21, features, timestamp=0.0)
    assert result["state"] == "FALL_SUSPECTED"
    assert result["fall_threshold"] == 0.20


def test_post_fall_stillness_confirms_once_after_three_seconds():
    verifier = PostFallVerifier(threshold=0.30)
    features = {name: 0.0 for name in verifier.config.motion_limits()}
    features["person_detected"] = 1
    assert verifier.update(1, 0.9, features, 0)["state"] == "FALL_SUSPECTED"
    events = []
    for i in range(1, 32):
        result = verifier.update(1, 0.1, features, i / 10)
        if result["event"]:
            events.append(result["event"])
    assert len(events) == 1
    assert result["state"] == "CONFIRMED_FALL"


def test_rejected_pose_is_not_treated_as_person_disappearance():
    p = _pipeline()
    for i in range(60):
        p.update(1, pose(), (20, 20, 100, 220), 0.9, i / 30)
    result = p.update(1, timestamp=60 / 30, pose_rejected=True)
    assert result["person_detected"] == 0
    assert 1 not in p.absent_tracks
    assert result["buffer_frames"] == 60
