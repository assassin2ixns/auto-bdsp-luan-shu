"""Replay static phases using a monotonic clock, without touching a controller."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from auto_bdsp_rng.automation.auto_rng.park_light import ParkLight


@pytest.fixture
def rig():
    run = SimpleNamespace(now=0., cancelled=False, requests=[], events=[])
    run.light = ParkLight(
        threshold=.75,
        stopped=lambda: run.cancelled,
        send=lambda phase, check: run.requests.append((run.now, phase, check)) is None,
        emit=lambda event, **data: run.events.append((event, data)),
        clock=lambda: run.now,
    )
    return run


@pytest.mark.parametrize("phase", ["position", "seed"])
def test_7_or_12_or_40_blinks_need_no_count_milestone(rig, phase):
    # 128.091 s calibration from the failed third segment.
    for i in range(1281):
        rig.now = i / 10
        rig.light.capture(phase)
        rig.light.preview(rig.now, .93)
    assert [time for time, _, _ in rig.requests] == [60, 120]
    assert [e for e, _ in rig.events] == ["awake.request", "awake.request"]


def test_final_wait_527_advances_preserves_quiet_guard(rig):
    for step in range(528):
        for fraction in range(10):
            rig.now = (step + fraction / 10) * 1.018
            if fraction == 0:
                rig.light.wait((527 - step) * 1.018)
            rig.light.preview(rig.now, .96)
    assert len(rig.requests) == 8
    assert all(t < 527 * 1.018 - 20 for t, _, _ in rig.requests)
    assert not rig.requests[-1][2]()


def test_drop_if_stopped_stale_or_cancelled_before_backend_press(rig):
    def tick(now, score=.94):
        rig.now = now
        rig.light.wait(130 - now)
        rig.light.preview(now, score)

    tick(0)
    tick(60, .20)
    tick(60.1, None)
    tick(60.2, .79)
    tick(60.3)
    tick(60.4)
    assert not rig.requests
    tick(60.5)
    check = rig.requests[-1][2]
    assert check()
    rig.cancelled = True
    assert not check()
    rig.cancelled = False
    rig.light.clear()
    assert not check()
    tick(60.6)
    assert not check()


def test_stale_permission_or_stale_preview_never_authorizes_a_press(rig):
    rig.light.capture("position")
    for i in range(10):
        rig.now = 62 + i / 10
        rig.light.preview(rig.now, .99)
    for i in range(10):
        rig.now = 63 + i / 10
        rig.light.capture("position")
        rig.light.preview(rig.now - 2, .99)
    for i in range(1000):
        rig.now = 64 + i / 10
        rig.light.capture("script")
        rig.light.preview(rig.now, .98)
    assert not rig.requests


def test_expire_at_quiet_deadline_between_live_ticks(rig):
    for instant in (0, 59.8, 59.9, 60):
        rig.now = instant
        rig.light.wait(80.1 - instant)
        rig.light.preview(instant, .98)
    check = rig.requests[-1][2]
    assert check()
    rig.now += .15
    assert not check()


def test_device_error_is_rate_limited_and_diagnostic(rig):
    def busy(*args):
        raise RuntimeError("disconnect")

    rig.light._send = busy
    for i in range(720):
        rig.now = i / 10
        rig.light.capture("seed")
        rig.light.preview(rig.now, .90)
    assert [(e, f["queued"], f["error"]) for e, f in rig.events] == [
        ("awake.request", False, "RuntimeError")
    ]


def test_native_backend_rechecks_permission_after_task_is_queued():
    from concurrent.futures import Future
    from auto_bdsp_rng.ui.easycon_panel import EasyConPanel, EasyConStatus

    queue, sent = [], []
    backend = SimpleNamespace(press=lambda button, ms: sent.append((button, ms)))
    panel = SimpleNamespace(
        _capture_keep_awake_shutting_down=False, _native_run_reserved=False,
        _is_native_mode=lambda: True, _native_connection_busy=lambda: False,
        _native_status=lambda: EasyConStatus.BRIDGE_CONNECTED, _ensure_native_backend=lambda: backend,
        _capture_keep_awake_future=None, _capture_keep_awake_task_id=0,
        _ensure_capture_keep_awake_executor=lambda: SimpleNamespace(
            submit=lambda fn: queue.append(fn) or Future()
        ),
    )
    active = True
    assert EasyConPanel.request_capture_keep_awake(panel, 0, 0, phase="position", allowed=lambda: active)
    active = False
    with pytest.raises(RuntimeError):
        queue.pop()()
    assert not sent
    panel._capture_keep_awake_future = None
    active = True
    assert EasyConPanel.request_capture_keep_awake(panel, 0, 0, phase="wait", allowed=lambda: active)
    queue.pop()()
    assert sent == [("L", 100)]


def test_repeated_broker_packet_is_not_multiple_confirmations(rig, tmp_path):
    from auto_bdsp_rng.blink_detection import BlinkCaptureConfig
    from auto_bdsp_rng.blink_detection.project_xs import PreviewFrameCapture

    packet = SimpleNamespace(frame=object(), timestamp_ns=60_000_000_000, sequence=5)
    client = SimpleNamespace(read_latest=lambda: packet)
    source = PreviewFrameCapture(BlinkCaptureConfig(
        tmp_path / "test.png", (0, 0, 40, 40), source="broker", frame_source_factory=lambda: client
    ))
    try:
        rig.light.capture("seed")
        for i in range(5):
            rig.now = 60 + i / 100
            rig.light.capture("seed")
            assert source.read() is packet.frame and source.latest_frame_at == 60
            rig.light.preview(source.latest_frame_at, .97)
        assert not rig.requests
        for i in range(2):
            rig.now += .04
            packet.sequence += 1
            packet.timestamp_ns = round(rig.now * 1e9)
            source.read()
            rig.light.preview(source.latest_frame_at, .97)
        assert len(rig.requests) == 1
    finally:
        source.release()
