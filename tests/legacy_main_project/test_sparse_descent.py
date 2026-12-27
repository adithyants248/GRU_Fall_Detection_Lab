"""Synthetic 3-5 FPS regressions; these are NOT real-camera accuracy tests."""
import numpy as np
import pytest

from src.api.context import ApplicationContext
from src.core.fall_detection.transition import TransitionEvidence
from test_live_safety import pipeline
from test_temporal_onset import observation, raw


@pytest.mark.parametrize("interval", [.2, .25, .3])
def test_two_observed_descent_steps_reach_pending_at_webcam_cadence(interval):
    gate = TransitionEvidence()
    for i in range(10):
        assert not gate.update(raw(), i * interval, True)
    assert gate.diagnostics["temporal"]["baseline_ready"]
    assert not gate.update(raw(.5), 10 * interval, True)
    assert gate.update(raw(1), 11 * interval, True)
    d = gate.diagnostics
    assert not d["geometry_supported"]
    assert d["temporal"]["movement_observations"] == 2
    assert d["temporal"]["coherent_motion"]
    assert d["temporal"]["endpoint_passed"]


def run_episode(p, interval, start=0., activity="bed", interruption=None):
    """Warm up upright, descend in two steps, then hold the endpoint >10s."""
    for i in range(130):
        fraction = 0 if i < 75 else .5 if i == 75 else 1
        kp, box = observation(fraction, activity)
        # Image-scale motion must finish before the unchanged quiet gate passes.
        kp, box = kp * 2, tuple(v * 2 for v in box)
        timestamp = start + i * interval
        if interruption == "missing" and i == 80:
            kp, box = None, None
        elif interruption == "invalid" and i == 80:
            kp[11:13] = np.nan
        elif interruption == "movement" and i >= 80:
            kp[:, 0] += 40
        elif interruption == "gap" and i >= 80:
            timestamp += .6
        yield p.update(0, kp, box, .9, timestamp)


@pytest.mark.parametrize("interval", [.2, .25, .3])
def test_sparse_descent_quiet_verification_one_event_and_explicit_rearm(interval):
    p = pipeline()
    context = ApplicationContext(demo_enabled=False)
    ids = []
    for start in (0., 50.):
        saw_suspicion = False
        event_count = len(context.falls.list_all())
        for result in run_episode(p, interval, start):
            if result["state"] == "FALL_SUSPECTED" and not saw_suspicion:
                saw_suspicion = True
                assert result["elapsed_seconds"] == 0
                assert result["transition_diagnostics"]["quiet"]
            if result["event"]:
                event = result["event"]
                assert event["timestamp"] - event["suspected_at"] >= 3.
                ids.append(event["event_id"])
            # Delivery and repeated polling must not create duplicates.
            context.consume_verification_result(result)
            context.consume_verification_result(result)
        assert saw_suspicion
        assert len(context.falls.list_all()) == event_count + 1
        assert result["state"] == "CONFIRMED_FALL"
        assert result["reason"] == "awaiting_reset"
        assert result["event"] is None
        event = context.caregiver.acknowledge_event(ids[-1], "test-caregiver")
        assert context.view(event).simulated is False
        assert p.verifier._tracks[0].state.value == "CONFIRMED_FALL"
        p.reset(0)  # Same inference reset invoked by the existing camera rearm.
        assert context.falls.get(ids[-1]) == event
    assert len(set(ids)) == 2


@pytest.mark.parametrize("activity", ["sitting", "bending", "walking"])
@pytest.mark.parametrize("interval", [.2, .25, .3])
def test_sparse_normal_activities_do_not_confirm(activity, interval):
    for result in run_episode(pipeline(), interval, activity=activity):
        assert result["state"] == "NORMAL"
        assert result["event"] is None


@pytest.mark.parametrize("interruption", ["missing", "invalid", "movement", "gap"])
def test_unobserved_or_moving_endpoint_cannot_count_as_inactivity(interruption):
    results = list(run_episode(pipeline(), .25, interruption=interruption))
    assert any(r["state"] == "FALL_SUSPECTED" for r in results[:80])
    assert all(r["event"] is None for r in results)
    assert results[-1]["state"] == "NORMAL"


@pytest.mark.parametrize("interval", [.2, .25, .3])
@pytest.mark.parametrize("fractions", [(1., 1., 1.), (.95, 1., 1.), (.5, 0., 1.)])
def test_single_jump_or_incoherent_motion_is_not_sparse_descent(interval, fractions):
    gate = TransitionEvidence()
    for i in range(10):
        gate.update(raw(), i * interval, True)
    for i, fraction in enumerate((*fractions, *([1.] * 15)), 10):
        assert not gate.update(raw(fraction), i * interval, True)


def test_static_low_posture_and_low_probability_do_not_create_events():
    p = pipeline()
    for i in range(130):
        assert p.update(0, *observation(1), .9, i * .25)["state"] == "NORMAL"
    p = pipeline()
    p.model.predict.return_value = [[.29]]
    results = list(run_episode(p, .25))
    assert any(r["transition_supported"] for r in results)
    assert all(r["state"] == "NORMAL" for r in results)
