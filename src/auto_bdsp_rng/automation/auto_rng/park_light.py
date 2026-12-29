"""Guarded screen-awake input for the zoomed eye view in Ramanas Park.

No polling thread and no sleeps. The automation worker grants short-lived
permission, the UI verifies live video, then the device worker rechecks the
permission just before pressing. Missing any one of these means no input.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable


PERIOD_S = 60.0
QUIET_S = 20.0
FRESH_S = 0.5


class ParkLight:
    def __init__(
        self, *, threshold: float, stopped: Callable[[], bool],
        send: Callable[[str, Callable[[], bool]], bool], emit: Callable[..., None],
        clock: Callable[[], float] = time.monotonic,
    ):
        self._threshold = max(0.80, threshold)
        self._clock, self._stopped, self._send, self._emit = clock, stopped, send, emit
        self._permit: tuple[str, float, float] | None = None
        self._seen: tuple[str, float] | None = None
        self._last_frame = -math.inf
        self._good = 0
        self._due = self._report = 0.0

    def clear(self) -> None:
        self._permit = None

    def _renew(self, phase: str, duration: float) -> None:
        now = self._clock()
        old = self._permit
        start = old[1] if old and old[0] == phase else now
        self._permit = (phase, start, now + duration)

    def capture(self, phase: str) -> None:
        # Called for each new observation frame, independent of blink count.
        if phase in ("seed", "position"):
            self._renew(phase, 1.5)
        else:
            self.clear()

    def wait(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds <= QUIET_S:
            self.clear()
            return
        # Final wait ticks once per 1.018 seconds. Never extend permission
        # beyond the absolute quiet deadline, even if a frame arrives late.
        self._renew("wait", min(1.6, seconds - QUIET_S))

    def preview(self, captured: float, score: float | None) -> None:
        """Called only from UI preview delivery. No video means no button."""
        permit = self._permit
        now = self._clock()
        if not permit or now >= permit[2] or self._stopped():
            self._good = 0
            return
        phase, start, _ = permit
        if self._seen != (phase, start):
            self._seen = (phase, start)
            self._good = 0
            self._due = start + PERIOD_S
        if captured == self._last_frame and 0 <= now - captured < FRESH_S:
            return  # A repeated broker packet cannot improve confidence.
        fresh = 0 <= now - captured < FRESH_S and captured > self._last_frame
        if not fresh or captured - self._last_frame > FRESH_S:
            self._good = 0
        self._last_frame = captured
        if fresh and score is not None and self._threshold <= score <= 1.0:
            self._good += 1
        else:
            self._good = 0
        if now < self._due:
            return
        if self._good < 3:
            if now >= self._report:
                self._report = now + 15.0
                self._emit("awake.skip", phase=phase, reason="eye_unconfirmed", fresh=fresh, score=score)
            return

        def allowed() -> bool:
            current = self._permit
            instant = self._clock()
            return (current is not None and current[:2] == (phase, start)
                    and instant < min(current[2], captured + FRESH_S)
                    and self._good >= 3 and not self._stopped())

        if not allowed():
            return
        error = ""
        try:
            queued = self._send(phase, allowed)
        except Exception as exc:
            queued, error = False, type(exc).__name__
        # No bursts following a suspended preview or a busy device.
        self._due = now + (PERIOD_S if queued else 15.0)
        self._emit("awake.request", phase=phase, elapsed_s=round(now - start, 2),
                   score=round(score, 4), button="L", press_ms=100, queued=queued, error=error)
