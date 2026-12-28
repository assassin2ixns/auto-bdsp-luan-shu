"""Synthetic player observations only; no camera, controller, or saved profiles."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from auto_bdsp_rng.blink_detection import early_seed, project_xs
from auto_bdsp_rng.blink_detection.models import BlinkCaptureConfig, BlinkObservation, ProjectXsTrackingConfig
from auto_bdsp_rng.rng_core import BDSPXorshift, SeedState32
from tests.test_project_xs_capture import _FakeCv2, _FakeEyeImage


def _game(advance=0):
    rng = BDSPXorshift(SeedState32(0x12345678, 0x9ABCDEF0, 0x11111111, 0x22222222))
    rng.advance(advance)
    blinks, intervals, states = [], [], []
    distance = 0
    while len(blinks) < 40:
        distance += 1
        before = SeedState32(*rng.words)
        value = rng.next()
        if not value & 14:
            states.append(before)
            intervals.append(distance)
            blinks.append(value & 1)
            distance = 0
    return blinks, intervals, states


def _config():
    capture = BlinkCaptureConfig(eye_image_path=Path("eye.png"), roi=(0, 0, 1, 1), monitor_window=False)
    # The Regis config has pokemon_npc=1 in its separate timeline settings.
    return ProjectXsTrackingConfig(Path("seed.json"), capture, npc=0, pokemon_npc=1)


def _capture(monkeypatch, mode, b, x, *, events=None, stop=None):
    times, scores, onsets = [1000.0], [], []
    for blink, gap in zip(b, x, strict=True):
        onset = (onsets[-1] if onsets else 1000.0) + gap * 1.017
        onsets.append(onset)
        times.append(onset)
        scores.append(0.45)
        if blink:
            times.append(onset + 0.4)
            scores.append(0.45)
        times.append(onset + 0.75)
        scores.append(1.0)
    clock = iter(times)
    cv = _FakeCv2(scores)
    monkeypatch.setattr(project_xs, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(project_xs, "_load_cv2", lambda: cv)
    monkeypatch.setattr(project_xs, "_read_grayscale_image", lambda _path: _FakeEyeImage())
    progress = []
    cfg = _config()
    observation = project_xs.capture_player_blinks(
        cfg.capture, show_window=False, should_stop=stop, early_mode=mode, early_tracking=cfg,
        early_diagnostic=events.append if events is not None else None,
        progress_callback=lambda n, total: progress.append((n, total)),
    )
    return observation, onsets, progress


@pytest.mark.parametrize("advance,final_blink", [(0, 1), (100, 0)])
def test_fast_uses_confirmed_type_and_initial_onset_without_elapsed_adjustment(monkeypatch, advance, final_blink):
    b, x, states = _game(advance)
    events = []
    obs, onsets, progress = _capture(monkeypatch, "fast", b, x, events=events)
    assert obs.blinks == tuple(b[:33]) and obs.blinks[-1] == final_blink
    assert obs.offset_time == onsets[32]
    assert progress[-1] == (33, 33)
    assert (30, 40) in progress
    monkeypatch.setattr(project_xs, "_load_module", lambda _: pytest.fail("Fast path invoked the 40-blink solver"))
    assert project_xs.recover_seed_from_observation(obs).state == states[32]
    assert [e["event"] for e in events] == ["early.verified", "early.used"]
    assert events[0]["candidates"] == 256 and events[0]["solve_ms"] >= 0
    with pytest.raises(ValueError):
        project_xs.recover_seed_from_observation(obs, npc=1)
    with pytest.raises(ValueError):
        project_xs.recover_seed_from_observation(replace(obs, intervals=(0,) * 33))


def test_shadow_includes_held_out_tail_and_uses_real_reference(monkeypatch):
    b, x, states = _game()
    events = []
    obs, onsets, progress = _capture(monkeypatch, "shadow", b, x, events=events)
    assert obs.blinks == tuple(b) and obs.offset_time == onsets[-1]
    assert progress[-1] == (40, 40)
    assert project_xs.recover_seed_from_observation(obs).state == states[-1]
    assert events[-1]["event"] == "early.shadow"
    assert events[-1]["matched"] is True and events[-1]["tail_consistent"] is True
    assert events[-1]["saved_seconds"] == pytest.approx(sum(x[33:]) * 1.017)


def test_shadow_never_overrides_disagreement_or_masks_reference_failure(monkeypatch):
    b, x, states = _game()
    b[-1] ^= 1
    events = []
    obs, _, _ = _capture(monkeypatch, "shadow", b, x, events=events)
    other = states[37]
    reference = SimpleNamespace(recov=lambda *_a, **_k: SimpleNamespace(get_state=lambda: other.words))
    monkeypatch.setattr(project_xs, "_load_module", lambda _: reference)
    assert project_xs.recover_seed_from_observation(obs).state == other
    assert events[-1]["matched"] is False and events[-1]["tail_consistent"] is False

    def failure(*args, **kw):
        raise AssertionError("bad input")

    reference.recov = failure
    with pytest.raises(project_xs.ProjectXsSeedRecoveryError):
        project_xs.recover_seed_from_observation(obs)
    assert events[-1]["reason"] == "reference_failed" and events[-1]["matched"] is None


@pytest.mark.parametrize("change", ["type", "gap", "missing", "confirmation", "solver_error", "ambiguous"])
def test_fallback_finishes_same_capture_with_original_40th_onset(monkeypatch, change):
    b, x, states = _game()
    if change == "type":
        b[11] ^= 1
    elif change == "gap":
        x[12] += 1
    elif change == "missing":
        del b[10]
        b.append(0)
        x[11] += x[10]
        del x[10]
        x.append(2)
    elif change == "confirmation":
        b[32] ^= 1
    elif change == "solver_error":
        def fail(_):
            raise RuntimeError("simulated")

        monkeypatch.setattr(early_seed, "check_prefix", fail)
    else:
        monkeypatch.setattr(early_seed, "_proposals", lambda *_: iter([states[0], states[0]]))
    events = []
    obs, onsets, progress = _capture(monkeypatch, "fast", b, x, events=events)
    assert type(obs) is BlinkObservation
    assert obs.blinks == tuple(b) and obs.intervals[1:] == tuple(x[1:])
    assert obs.offset_time == onsets[-1]
    assert progress == [(n, 40) for n in range(1, 41)]
    assert len(events) == 1 and events[0]["event"] == "early.fallback"
    if change == "confirmation":
        assert events[0]["reason"] == "confirmation_failed"


def test_default_disabled_scope_guards_and_bad_intervals(monkeypatch):
    cfg = _config()
    excluded = [
        None, replace(cfg, npc=1), replace(cfg, reidentify_1_pk_npc=True),
        replace(cfg, capture=replace(cfg.capture)),
    ]
    assert all(early_seed.EarlyAttempt.create(cfg.capture, item, "fast", None) is None for item in excluded)
    for count in (7, 20, 33, 64):
        capture = replace(cfg.capture, blink_count=count)
        assert early_seed.EarlyAttempt.create(capture, replace(cfg, capture=capture), "fast", None) is None
    for gap in (0, -1, 10**7):
        obs = BlinkObservation((0,) * 33, (gap,) * 33)
        assert early_seed.check_prefix(obs)[1] == "invalid_intervals"
    b, x, _ = _game()
    events = []
    obs, _, _ = _capture(monkeypatch, "off", b, x, events=events)
    assert type(obs) is BlinkObservation and len(obs.blinks) == 40
    assert not events


def test_stop_requested_during_fast_confirmation_discards_result(monkeypatch):
    b, x, _ = _game()
    events = []
    with pytest.raises(project_xs.ProjectXsIntegrationError, match="stopped"):
        _capture(monkeypatch, "fast", b, x, events=events, stop=lambda: bool(events))
    assert [e["event"] for e in events] == ["early.verified"]
