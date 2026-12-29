"""Detect and safely leave the Nintendo Switch zoom accessibility overlay."""

from __future__ import annotations

import time
from collections.abc import Callable

from auto_bdsp_rng.automation.auto_rng.dialog_timing import read_paddle_ocr_text


ZOOM_EXIT_SCRIPT_NAME = "自动退出放大模式"
ZOOM_EXIT_SCRIPT = """WAIT 2000
HOME DOWN
WAIT 100
HOME UP
WAIT 50
HOME DOWN
WAIT 100
HOME UP
WAIT 1000
"""
ZOOM_OVERLAY_KEYWORDS = ("缩放", "縮放", "锁定", "鎖定", "重新调整", "重新調整")
ZOOM_CONFIRMATION_DELAY_SECONDS = 0.1


def contains_zoom_overlay_text(text: object) -> bool:
    normalized = "".join(str(text).split())
    return any(keyword in normalized for keyword in ZOOM_OVERLAY_KEYWORDS)


def detect_zoom_overlay(
    frame: object,
    *,
    read_text: Callable[[object], str] = read_paddle_ocr_text,
) -> bool:
    """OCR the complete capture frame; the overlay may be at any position."""
    return contains_zoom_overlay_text(read_text(frame))


def _recover_ns2_zoom(
    capture: Callable[[], object],
    run: Callable[[str, str], object],
    detect: Callable[[object], bool],
    sleep: Callable[[float], None],
    stopped: Callable[[], bool],
    diagnostic: Callable[[str], None] | None,
) -> bool:
    """A delayed capture can still show the overlay after a successful exit.

    Only sample again. Repeating the toggle would re-enter Zoom if the video
    pipeline lagged behind the console. A transition frame is not a vote.
    """
    def report(message: str) -> None:
        if diagnostic is not None:
            diagnostic(message)

    def confirm(*, after: bool) -> str:
        observations: list[str] = []
        stage = "after" if after else "before"
        for attempt in range(6 if after else 4):
            if stopped():
                return "stopped"
            if after or attempt:
                sleep(0.25 if after else ZOOM_CONFIRMATION_DELAY_SECONDS)
            if stopped():
                return "stopped"
            frame = capture()
            if stopped():
                return "stopped"
            if frame is None or getattr(frame, "size", None) == 0:
                vote = "empty"
            elif getattr(frame, "ndim", 0) in (2, 3) and frame[::8, ::8].max() < 24:
                vote = "black"
            else:
                vote = "zoom" if detect(frame) else "clear"
            if stopped():
                return "stopped"
            observations.append(vote)
            if (len(observations) >= 2 and observations[-2] == vote
                    and (vote == "clear" or (vote == "zoom" and not after))):
                report(stage + ":" + ",".join(observations))
                return vote
        report(stage + ":" + ",".join(observations))
        detail = "双 HOME 后未能连续两次确认缩放已退出" if after else "无法稳定确认缩放状态"
        raise RuntimeError(detail + "，已暂停。请检查视频源和主机画面，未继续发送 HOME 或执行测种脚本。")

    if confirm(after=False) != "zoom" or stopped():
        return False
    result = run(ZOOM_EXIT_SCRIPT, ZOOM_EXIT_SCRIPT_NAME)
    if stopped():
        return False
    status = getattr(result, "status", None)
    code = getattr(result, "exit_code", None)
    if code not in (None, 0) or (status is not None and getattr(status, "value", status) != "COMPLETED"):
        report(f"dispatch:{status}/{code}")
        raise RuntimeError("退出缩放脚本已取消或执行失败，请核对主机画面，未继续执行测种脚本。")
    return confirm(after=True) == "clear" and not stopped()


def recover_zoom_overlay(
    capture_frame: Callable[[], object],
    run_script_text: Callable[[str, str], object],
    *,
    detect_overlay: Callable[[object], bool] = detect_zoom_overlay,
    sleep: Callable[[float], None] = time.sleep,
    should_stop: Callable[[], bool] | None = None,
    ns2_confirm: bool = False,
    ns2_diagnostic: Callable[[str], None] | None = None,
) -> bool:
    """Exit Zoom only while the enclosing automation remains active.

    Stop checks bracket every capture, confirmation wait, and HOME dispatch so
    a late stop cannot start a recovery script or overwrite the stopped state.
    """
    is_stopped = should_stop or (lambda: False)
    if ns2_confirm:
        return _recover_ns2_zoom(
            capture_frame, run_script_text, detect_overlay, sleep, is_stopped, ns2_diagnostic,
        )
    if is_stopped():
        return False
    first_frame = capture_frame()
    if is_stopped() or not detect_overlay(first_frame):
        return False
    sleep(ZOOM_CONFIRMATION_DELAY_SECONDS)
    if is_stopped():
        return False
    second_frame = capture_frame()
    if is_stopped() or not detect_overlay(second_frame):
        return False
    if is_stopped():
        return False
    run_script_text(ZOOM_EXIT_SCRIPT, ZOOM_EXIT_SCRIPT_NAME)
    if is_stopped():
        return False
    clear_frame = capture_frame()
    if is_stopped():
        return False
    if detect_overlay(clear_frame):
        raise RuntimeError("双 HOME 后仍检测到缩放模式")
    sleep(ZOOM_CONFIRMATION_DELAY_SECONDS)
    if is_stopped():
        return False
    final_frame = capture_frame()
    if is_stopped():
        return False
    if detect_overlay(final_frame):
        raise RuntimeError("双 HOME 后仍检测到缩放模式")
    return True
