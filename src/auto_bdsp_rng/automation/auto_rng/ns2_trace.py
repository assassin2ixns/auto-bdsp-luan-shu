"""One JSON object per event in the existing rotating run log. No separate storage."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from .models import AutoRngSeedResult
from .dex_planner import DexPlan


class Ns2Trace:
    """Each worker owns one trace. Its wall clock and phase clocks are independent."""

    def __init__(self, run_id: str = "", write: Callable[[str], None] | None = None):
        self.run_id = run_id
        self.write = write
        self.round = self.segment = self.sequence = 0
        self.origin = time.perf_counter()

    def emit(self, event: str, **data: Any) -> None:
        if self.write is None:
            return
        self.sequence += 1
        try:
            record = dict(schema=1, run=self.run_id, seq=self.sequence, round=self.round,
                          segment=self.segment, t_ms=round(1000*(time.perf_counter()-self.origin)),
                          event=event, **data)
            self.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=str))
        except Exception:
            # A disconnected diagnostic sink must never replay controller input.
            return

    def on_early(self, data: dict[str, object]) -> None:
        self.emit(**data)


def seed_hex(value: AutoRngSeedResult) -> str:
    words = getattr(value.seed, "format_seed64_pair", None) or getattr(value.seed, "format_seeds", None)
    return " ".join(words()) if words else value.seed_text


def script_id(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class Segment:
    start: AutoRngSeedResult
    requested: int
    predicted: int
    trigger: int | None
    plan: DexPlan | None
    started: float
    ended: float

    def metrics(self, end: AutoRngSeedResult, absolute: int | None) -> dict:
        """A new seed has a new origin. Only compare it via a verified distance."""
        script = max(0.0, self.ended - self.started)
        begin = self.start.measured_at if self.start.measured_at is not None else self.started
        span = end.measured_at - begin if end.measured_at is not None else None
        values = dict(before=seed_hex(self.start), after=seed_hex(end),
                      from_adv=self.start.current_advances, to_adv=absolute, requested=self.requested,
                      predicted=self.predicted, trigger=self.trigger,
                      script_s=round(script, 3), span_s=round(span, 3) if span is not None else None,
                      position_s=round(end.measured_at-self.ended, 3) if end.measured_at is not None else None)
        if absolute is None or absolute <= self.start.current_advances:
            return dict(values, measured=False, delta=None, net_fps_est=None)
        delta = absolute - self.start.current_advances
        valid = (span is not None and span >= script > 0 and self.start.npc == end.npc == 0
                 and self.start.advance_mode == end.advance_mode == "linear")
        net = delta - span / 1.018 if valid else None
        return dict(values, measured=True, delta=delta, error=delta-self.predicted,
                    to_trigger=self.trigger - absolute if self.trigger is not None else None,
                    net_est=round(net, 1) if net is not None else None,
                    net_fps_est=round(net/script, 2) if net is not None and net > 0 else None,
                    overall_fps=round(delta/span, 2) if valid else None)
