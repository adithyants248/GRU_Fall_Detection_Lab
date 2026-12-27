"""Readiness/pose validity regressions; constructed inputs, not real fall trials."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from src.core.fall_detection.camera import pose_quality
from src.core.fall_detection.gru_inference import GRUInference, _SingleBatchGRU
from src.core.fall_detection.model_schema import FEATURE_NAMES
from test_gru_preprocessing import pose, Tensor
from test_live_safety import pipeline


def camera_source():
    from test_camera_source import CameraSourceTests
    return CameraSourceTests().source('clip.mp4')


def test_single_live_batch_avoids_dataset_prediction_loop():
    model = Mock(input_shape=(None, 60, 20), output_shape=(None, 1))
    model.predict_on_batch.return_value = np.array([[.4]], dtype=np.float32)
    tensor = np.zeros((1, 60, 20), dtype=np.float32)
    result = _SingleBatchGRU(model).predict(tensor)
    np.testing.assert_array_equal(result, model.predict_on_batch.return_value)
    model.predict_on_batch.assert_called_once_with(tensor)
    model.predict.assert_not_called()


def test_backend_priming_never_supplies_a_live_score_or_bypasses_sixty_rows():
    model = Mock(input_shape=(None, 60, 20), output_shape=(None, 1))
    model.predict_on_batch.return_value = np.array([[.99]], dtype=np.float32)
    keras = SimpleNamespace(models=SimpleNamespace(load_model=Mock(return_value=model)))
    with patch.dict('sys.modules', {'keras': keras}):
        p = GRUInference()
    assert not p.buffers and not p.verifier._tracks
    assert model.predict_on_batch.call_count == 1  # Discarded startup output.
    for i in range(65):
        r = p.update(0, pose(), (0, 0, 60, 120), .8, timestamp=i * .172)
        assert r['buffer_frames'] == min(i + 1, 60)
        assert r['warmup'] == (i < 59)
        assert r['temporal_ready'] == (i >= 59)
        assert (r['fall_probability'] is None) == (i < 59)
        assert r['event'] is None and not r['transition_supported']
        if i < 59:
            assert model.predict_on_batch.call_count == 1
            assert r['transition_diagnostics']['history_rows'] == 0
    assert r['transition_diagnostics']['temporal']['baseline_ready']
    batch = model.predict_on_batch.call_args.args[0]
    assert batch.shape == (1, 60, 20) and np.isfinite(batch).all()
    assert tuple(p.buffers[0].rows[-1]) == FEATURE_NAMES


def test_processing_gap_still_resets_window_and_requires_fresh_warmup():
    p = pipeline()
    for i in range(60):
        r = p.update(0, pose(), (0, 0, 60, 120), .8, timestamp=i * .172)
    assert r['temporal_ready']
    now = 59 * .172 + .578
    r = p.update(0, pose(), (0, 0, 60, 120), .8, timestamp=now)
    assert r['buffer_frames'] == 1 and r['fall_probability'] is None
    assert r['transition_diagnostics']['reset_before_update'] == 'observation_gap'
    assert r['event'] is None
    for i in range(1, 60):
        r = p.update(0, pose(), (0, 0, 60, 120), .8, timestamp=now + i * .172)
    assert r['buffer_frames'] == 60 and r['temporal_ready']
    assert not r['transition_supported'] and r['event'] is None


@pytest.mark.parametrize('axis,value,reason', [
    (1, 479, 'core_keypoints_clipped_or_missing'),
    (1, 480, 'core_keypoints_clipped_or_missing'),
    (0, 639, 'core_keypoints_clipped_or_missing'),
    (0, 0, 'core_keypoints_clipped_or_missing'),
    (1, float('nan'), 'nonfinite_core_keypoints'),
    (1, float('inf'), 'nonfinite_core_keypoints'),
])
def test_clipped_and_nonfinite_core_are_not_valid_observations(axis, value, reason):
    kp = pose()
    kp[11, axis] = value
    q = pose_quality(dict(keypoints=kp, bbox=(0, 0, 60, 120)), (480, 640, 3))
    assert not q['valid'] and q['reason'] == reason


@pytest.mark.parametrize('scores', [np.zeros(17), np.full(17, np.nan)])
def test_absent_joint_confidence_rejects_unknown_torso(scores):
    q = pose_quality(dict(keypoints=pose(), bbox=(0, 0, 60, 120)), (480, 640, 3), scores)
    assert not q['valid'] and q['reason'] == 'unobserved_core_keypoints'


def test_low_but_positive_core_confidence_is_accepted():
    scores = np.full(17, .8)
    scores[[5, 6, 11, 12]] = .024
    q = pose_quality(dict(keypoints=pose(), bbox=(0, 0, 60, 120)), (480, 640, 3), scores)
    assert q['valid']
    assert q['minimum_core_confidence'] == .024


def test_near_zero_core_confidence_is_rejected():
    scores = np.full(17, .8)
    scores[[5, 6, 11, 12]] = .005
    q = pose_quality(dict(keypoints=pose(), bbox=(0, 0, 60, 120)), (480, 640, 3), scores)
    assert not q['valid']
    assert q['reason'] == 'low_core_keypoint_confidence'


def test_confidence_above_floor_is_accepted():
    q = pose_quality(dict(keypoints=pose(), bbox=(0, 0, 60, 120)), (480, 640, 3), np.full(17, .1))
    assert q['valid'] and q['minimum_core_confidence'] == .1


@pytest.mark.parametrize('person,reason', [
    ({}, 'person_missing'),
    ({'keypoints': np.zeros((3, 2))}, 'invalid_keypoint_shape'),
    ({'keypoints': pose()}, 'invalid_person_box'),
    ({'keypoints': pose(), 'bbox': (0, 0, 60, 0)}, 'invalid_person_box'),
])
def test_invalid_pose_or_box_is_explicit(person, reason):
    assert pose_quality(person, (480, 640, 3))['reason'] == reason


def test_clipped_camera_pose_cannot_supply_probability_or_reuse_onset():
    source = camera_source()
    source.inference = pipeline()
    for _ in range(65):
        r = next(source.read()[1])
    assert r['temporal_ready'] and r['fall_probability'] is not None
    kp = pose()
    kp[11:13, 1] = 199  # Actual synthetic frame height is 200.
    source.pose.return_value[0].keypoints.xy = Tensor([kp])
    calls = source.inference.model.predict.call_count
    for _ in range(65):
        r = next(source.read()[1])
        assert r['person_detected'] == 0 and r['fall_probability'] is None
        assert not r['pose_quality']['valid'] and r['event'] is None
    assert source.inference.model.predict.call_count == calls
    source.pose.return_value[0].keypoints.xy = Tensor([pose()])
    r = next(source.read()[1])
    assert r['buffer_frames'] == 60 and not r['warmup']
    assert r['pose_quality']['valid']
    assert r['transition_diagnostics']['reset_before_update'] is None
    assert r['transition_diagnostics']['history_rows'] == 0
    assert not r['transition_supported'] and r['event'] is None


def test_first_person_joint_scores_reach_quality_diagnostics():
    source = camera_source()
    source.inference = pipeline()
    source.pose.return_value[0].keypoints.conf = Tensor([np.full(17, .8)])
    assert next(source.read()[1])['pose_quality']['minimum_core_confidence'] == .8


def test_rejected_pose_every_six_frames_does_not_restart_identity_warmup():
    source = camera_source()
    source.inference = pipeline()
    clipped = pose()
    clipped[11:13, 1] = 199
    for i in range(90):
        rejected = i % 6 == 0
        source.pose.return_value[0].keypoints.xy = Tensor([clipped if rejected else pose()])
        r = next(source.read()[1])
        assert r['event'] is None
        if rejected:
            assert r['person_detected'] == 0 and r['fall_probability'] is None
            assert not r['transition_supported']
    assert r['buffer_frames'] == 60 and not r['warmup']
    assert r['fall_probability'] is not None
    batch = source.inference.model.predict.call_args.args[0]
    assert batch.shape == (1, 60, 20) and np.isfinite(batch).all()
    assert r['transition_diagnostics']['buffer_resets']['reacquisition'] == 0


def test_actual_disappearance_followed_by_rejected_pose_still_restarts_window():
    p = pipeline()
    for i in range(65):
        p.update(0, pose(), (0, 0, 60, 120), .8, timestamp=i / 30)
    p.update(0, timestamp=65 / 30)  # Real disappearance, not just bad geometry.
    p.update(0, timestamp=66 / 30, pose_rejected=True)
    r = p.update(0, pose(), (0, 0, 60, 120), .8, timestamp=67 / 30)
    assert r['buffer_frames'] == 1 and r['warmup']
    assert r['transition_diagnostics']['buffer_resets']['reacquisition'] == 1
    r = p.update(0, pose(), (0, 0, 60, 120), .8, timestamp=68 / 30)
    assert r['transition_diagnostics']['reset_before_update'] is None
    assert r['transition_diagnostics']['buffer_resets']['last_reason'] == 'reacquisition'


def test_rejected_pose_cancels_suspicion_without_resetting_model_history():
    from test_sparse_descent import run_episode
    p = pipeline()
    for r in run_episode(p, .25):
        if r['state'] == 'FALL_SUSPECTED':
            break
    else:
        pytest.fail('Synthetic descent did not establish suspicion')
    now = p.last_observed[0] + .1
    r = p.update(0, timestamp=now, pose_rejected=True)
    assert r['state'] == 'NORMAL' and r['event'] is None
    assert r['fall_probability'] is None and r['reason'] == 'missing_motion'
    assert r['buffer_frames'] == 60


def test_gap_reset_remains_visible_after_the_reset_frame():
    p = pipeline()
    p.update(0, pose(), timestamp=0)
    p.update(0, pose(), timestamp=.6)
    r = p.update(0, pose(), timestamp=.8)
    assert r['buffer_frames'] == 2 and r['warmup']
    assert r['transition_diagnostics']['reset_before_update'] is None
    assert r['transition_diagnostics']['buffer_resets'] == dict(
        observation_gap=1, reacquisition=0, last_reason='observation_gap',
        discarded_rows=1, interval_seconds=.6)
