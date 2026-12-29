"""NS2 zoom recovery may retry observations, never the HOME toggle."""

from types import SimpleNamespace

import numpy as np
import pytest

from auto_bdsp_rng.automation.auto_rng.zoom_recovery import (
    ZOOM_EXIT_SCRIPT, ZOOM_EXIT_SCRIPT_NAME, recover_zoom_overlay,
)
from auto_bdsp_rng.automation.easycon.models import EasyConStatus


def test_late_frames_and_clear_interrupted_by_an_overlay():
    frames = iter(["zoom", "zoom", "zoom", "clear", "zoom", "clear", "clear"])
    sleeps, scripts, log = [], [], []
    assert recover_zoom_overlay(
        lambda: next(frames), lambda text, name: scripts.append((text, name)),
        detect_overlay=lambda frame: frame == "zoom", sleep=sleeps.append,
        ns2_confirm=True, ns2_diagnostic=log.append,
    )
    assert log == ["before:zoom,zoom", "after:zoom,clear,zoom,clear,clear"]
    assert scripts == [(ZOOM_EXIT_SCRIPT, ZOOM_EXIT_SCRIPT_NAME)]
    assert len(sleeps) == 6 and all(t > 0 for t in sleeps)


def test_two_clear_frames_skip_toggle_after_one_false_positive():
    frames = iter(["zoom", "clear", "clear"])
    assert not recover_zoom_overlay(
        lambda: next(frames), lambda *_: pytest.fail("unexpected HOME"),
        detect_overlay=lambda frame: frame == "zoom", sleep=lambda _: None, ns2_confirm=True,
    )


@pytest.mark.parametrize("post", [
    ["zoom"] * 6, ["clear", "zoom"] * 3, [None] * 6,
    [np.zeros((40, 40, 3), dtype=np.uint8)] * 6,
])
def test_inconclusive_after_dispatch_fails_closed(post):
    frames = iter(["zoom", "zoom", *post])
    scripts = []
    with pytest.raises(RuntimeError, match="未能连续两次"):
        recover_zoom_overlay(
            lambda: next(frames), lambda text, name: scripts.append(name),
            detect_overlay=lambda frame: isinstance(frame, str) and frame == "zoom",
            sleep=lambda _: None, ns2_confirm=True,
        )
    assert scripts == [ZOOM_EXIT_SCRIPT_NAME]


def test_no_video_never_dispatches():
    with pytest.raises(RuntimeError, match="无法稳定"):
        recover_zoom_overlay(
            lambda: None, lambda *_: pytest.fail("unexpected HOME"),
            detect_overlay=lambda _: pytest.fail("invalid frame sent to OCR"),
            sleep=lambda _: None, ns2_confirm=True,
        )


@pytest.mark.parametrize("status,code", [
    (EasyConStatus.CANCELLED, None), (EasyConStatus.FAILED, 1), (EasyConStatus.COMPLETED, 130),
])
def test_controller_cancellation_without_runner_stop_does_not_start_seed_script(status, code):
    frames = iter(["zoom", "zoom"])
    with pytest.raises(RuntimeError, match="已取消或执行失败"):
        recover_zoom_overlay(
            lambda: next(frames), lambda *_: SimpleNamespace(status=status, exit_code=code),
            detect_overlay=lambda _: True, sleep=lambda _: None, ns2_confirm=True,
        )


@pytest.mark.parametrize("stop_on", ["before_sleep", "before_ocr", "dispatch", "after_sleep", "after_ocr"])
def test_stop_before_or_after_dispatch_is_final(stop_on):
    calls = []
    def event(name):
        assert stop_on not in calls
        calls.append(name)

    def capture():
        event("capture")
        return "after" if "dispatch" in calls else "before"

    def detect(stage):
        event(stage + "_ocr")
        return stage == "before"

    assert not recover_zoom_overlay(
        capture, lambda *_: event("dispatch"), detect_overlay=detect, ns2_confirm=True,
        sleep=lambda _: event(("after" if "dispatch" in calls else "before") + "_sleep"),
        should_stop=lambda: stop_on in calls,
    )
    assert calls[-1] == stop_on
