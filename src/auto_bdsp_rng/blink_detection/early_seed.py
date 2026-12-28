"""Optional early player-seed check for the NPC-free BDSP blink model.

The original forty-blink Project_Xs path remains the default and the reference.
Only use finalized blinks: the second half of a double can arrive after the
capture progress counter has moved. No UI, camera or gamepad operations here.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from time import perf_counter_ns

from auto_bdsp_rng.blink_detection.models import BlinkCaptureConfig, BlinkObservation, ProjectXsTrackingConfig
from auto_bdsp_rng.rng_core import BDSPXorshift, SeedState32

FIT = 30
CHECK = FIT + 3
REFERENCE = 40
# Bound work on the capture thread. Abnormal spans or underdetermined
# observations should go back to ordinary capture rather than drop frames.
MAX_SPAN = 1024
MAX_FREE_BITS = 9
Diagnostic = Callable[[dict[str, object]], None]


def _report(sink: Diagnostic | None, event: str, mode: str, reason: str, **metrics: object) -> None:
    if sink is not None:
        try:
            sink(dict(event="early." + event, mode=mode, reason=reason, **metrics))
        except Exception:
            # Diagnostic output must not interrupt live capture.
            pass


def _blink_rows(gaps: Sequence[int]) -> Iterator[list[int]]:
    """Follow the four low bits of BDSPXorshift.next at each observed blink."""
    a, b, c, d = ([1 << (32 * i + j) for j in range(32)] for i in range(4))
    for gap in gaps:
        for _ in range(gap):
            t = [x ^ y for x, y in zip(a, [0] * 11 + a)]
            a, b, c, d = b, c, d, [
                x ^ y ^ z ^ u for x, y, z, u in zip(t, t[8:] + [0] * 8, d, d[19:] + [0] * 19)
            ]
        yield d[:4]


def _proposals(blinks: Sequence[int], gaps: Sequence[int]) -> Iterator[SeedState32]:
    """Candidate states immediately before the first of thirty player blinks."""
    equations: dict[int, tuple[int, int]] = {}
    for blink, rows in zip(blinks, _blink_rows(gaps), strict=True):
        for bit, row in enumerate(rows):
            value = (blink >> bit) & 1
            while row:
                pivot = row.bit_length() - 1
                if pivot not in equations:
                    equations[pivot] = row, value
                    break
                previous, rhs = equations[pivot]
                row ^= previous
                value ^= rhs
            if not row and value:
                return
    free = [i for i in range(128) if i not in equations]
    if len(free) > MAX_FREE_BITS:
        return

    def complete(bits: int) -> int:
        for i, (lhs, rhs) in ordered:
            bits |= (rhs ^ ((bits & lhs).bit_count() & 1)) << i
        return bits

    ordered = sorted(equations.items())
    base = complete(0)
    # Toggle one free choice per proposal instead of solving anew each time.
    changes = [complete(1 << i) ^ base for i in free]
    bits = base
    for index in range(1 << len(free)):
        if index:
            bits ^= changes[(index & -index).bit_length() - 1]
        if bits:
            yield SeedState32(*(bits >> shift & 0xFFFFFFFF for shift in (0, 32, 64, 96)))


def _matches(state: SeedState32, blinks: Sequence[int], gaps: Sequence[int]) -> bool:
    """Reject missed or extra blinks as well as a different single/double type."""
    rng = BDSPXorshift(state)
    for expected, gap in zip(blinks, gaps, strict=True):
        for _ in range(gap - 1):
            if rng.next() & 14 == 0:
                return False
        if rng.next() & 15 != expected:
            return False
    return True


def check_prefix(observation: BlinkObservation) -> tuple[SeedState32 | None, str, int]:
    """Use 30 finalized player blinks, then independently check the next three.

    Output state is *before* blink 33, matching Project_Xs.recov's convention.
    The first interval is a capture-clock value, not an inter-blink gap.
    """
    blinks, intervals = observation.blinks, observation.intervals
    if len(blinks) != CHECK or len(intervals) != CHECK or any(v not in (0, 1) for v in blinks):
        return None, "invalid_blinks", 0
    gaps = (1, *intervals[1:])
    if min(gaps) <= 0 or sum(gaps) > MAX_SPAN:
        return None, "invalid_intervals", 0
    winner = None
    count = 0
    for state in _proposals(blinks[:FIT], gaps[:FIT]):
        count += 1
        if _matches(state, blinks[:FIT], gaps[:FIT]):
            if winner is not None:
                return None, "ambiguous", count
            winner = state
    if winner is None:
        return None, "no_candidate", count
    rng = BDSPXorshift(winner)
    rng.advance(sum(gaps[:FIT]))
    if not _matches(SeedState32(*rng.words), blinks[FIT:], gaps[FIT:]):
        return None, "confirmation_failed", count
    rng.advance(sum(gaps[FIT:]) - 1)
    return SeedState32(*rng.words), "verified", count


@dataclass(frozen=True)
class CheckedObservation(BlinkObservation):
    """Bind one successful check to the exact observation it came from."""

    mode: str = field(kw_only=True)
    prefix: BlinkObservation = field(kw_only=True)
    state: SeedState32 = field(kw_only=True)
    diagnostic: Diagnostic | None = field(default=None, kw_only=True, repr=False, compare=False)

    def fast_state(self, npc: int) -> SeedState32:
        if npc or self.mode != "fast" or self.blinks != self.prefix.blinks or self.intervals != self.prefix.intervals:
            raise ValueError("Early capture does not match the validated player observation")
        _report(self.diagnostic, "used", self.mode, "verified", blink_count=CHECK)
        return self.state

    def compare(self, reference: SeedState32 | None) -> None:
        """Compare at the *same* game tick, before either wall-clock adjustment."""
        if self.mode != "shadow":
            return
        if reference is None:
            _report(self.diagnostic, "shadow", self.mode, "reference_failed", matched=None)
            return
        tail = self.intervals[CHECK:]
        if len(tail) != REFERENCE - CHECK or min(tail) <= 0 or sum(tail) > MAX_SPAN:
            _report(self.diagnostic, "shadow", self.mode, "invalid_tail", matched=None)
            return
        rng = BDSPXorshift(self.state)
        rng.advance(sum(tail))
        matched = rng.words == reference.words
        tail_ok = _matches(self.state, self.blinks[CHECK - 1:], (1, *tail))
        _report(
            self.diagnostic, "shadow", self.mode, "matched" if matched else "mismatch",
            matched=matched, tail_consistent=tail_ok, blink_count=len(self.blinks),
            saved_seconds=round(self.offset_time - self.prefix.offset_time, 3),
        )


@dataclass
class EarlyAttempt:
    """Capture-local, opt-in probe. No result can carry over to the next run."""

    mode: str
    diagnostic: Diagnostic | None
    checked: CheckedObservation | None = None

    @classmethod
    def create(
        cls, config: BlinkCaptureConfig, tracking: ProjectXsTrackingConfig | None, mode: str,
        diagnostic: Diagnostic | None,
    ) -> EarlyAttempt | None:
        if mode == "off":
            return None
        if (
            mode not in ("fast", "shadow") or tracking is None or tracking.capture is not config
            or tracking.npc != 0 or tracking.reidentify_1_pk_npc or config.blink_count != REFERENCE
        ):
            _report(diagnostic, "skipped", mode, "ineligible", blink_count=config.blink_count)
            return None
        return cls(mode, diagnostic)

    def verify(self, blinks: list[int], intervals: list[int], onset: float, started: float) -> bool:
        """True only when fast mode may end the capture at this finalized blink."""
        observation = BlinkObservation.from_sequences(blinks, intervals, onset)
        start = perf_counter_ns()
        try:
            state, reason, candidates = check_prefix(observation)
        except Exception as error:
            state, reason, candidates = None, type(error).__name__, 0
        _report(
            self.diagnostic, "verified" if state is not None else "fallback", self.mode, reason,
            solve_ms=round((perf_counter_ns() - start) / 1e6, 3), candidates=candidates,
            blink_count=len(blinks), capture_seconds=round(onset - started, 3),
        )
        if state is None:
            return False
        self.checked = CheckedObservation(
            observation.blinks, observation.intervals, onset, mode=self.mode, prefix=observation,
            state=state, diagnostic=self.diagnostic,
        )
        return self.mode == "fast"
