"""Bounded BDSP player tracking after a long Pokédex advance.

For NPC=0 only. The normal Project_Xs adapter intentionally still has its
original first-hit semantics. These searches never accept an ambiguous blink
trace, and their working memory is independent of the target advance.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from operator import index

import numpy as np

from .cancellation import SearchCancellation
from .generators import BDSPXorshift
from .seed import SeedState32, U32_MAX

try:
    from . import _native
except ImportError:
    _native = None

LONG_BLINK_COUNT = 12
SHORT_BLINK_COUNT = 7
SHORT_WINDOW_LIMIT = 100_000


def _native_function(name: str, cancellation: SearchCancellation | None):
    if cancellation is not None:
        cancellation.check()
        if cancellation.native is None:
            return None
    # An older packaged extension can still serve the existing workflows.
    return getattr(_native, name, None)


def _valid_window(state: SeedState32, lo: int, hi: int) -> bool:
    return any(state.words) and 0 <= lo < hi <= U32_MAX + 1


def reidentify_unique(
    state: SeedState32,
    blinks: Sequence[int],
    intervals: Sequence[int],
    *,
    search_min: int,
    search_max: int,
    min_blinks: int = LONG_BLINK_COUNT,
    cancellation: SearchCancellation | None = None,
) -> int | None:
    """Return the unique last blink index in [search_min, search_max).

    The first interval is a capture timestamp sentinel. The following gaps
    and *all* blink types must match consecutive player blinks. As in
    Project_Xs, index 0 means the first output from state. The caller adds
    any wall-clock compensation after the search. None requests a full seed
    measurement, including on a second match or an incomplete observation.
    Explicitly requesting 7–11 blinks is only supported for a short probe
    spanning at most 100,000 possible end positions.
    """
    native = _native_function("reidentify_unique", cancellation)
    if not _valid_window(state, search_min, search_max):
        return None
    minimum = SHORT_BLINK_COUNT if search_max - search_min <= SHORT_WINDOW_LIMIT else LONG_BLINK_COUNT
    if min_blinks < SHORT_BLINK_COUNT or len(blinks) < max(minimum, min_blinks) or len(blinks) != len(intervals):
        return None
    try:
        kinds = tuple(map(index, blinks))
        gaps = tuple(map(index, intervals[1:]))
    except TypeError:
        return None
    if any(kind not in (0, 1) for kind in kinds) or any(gap <= 0 for gap in gaps):
        return None
    span = sum(gaps)
    if span >= search_max:
        return None
    if native is not None:
        result = native(
            *state.seed64_pair, kinds, gaps, search_min, search_max,
            cancel_token=cancellation.native if cancellation is not None else None,
        )
        if cancellation is not None:
            cancellation.check()
        return result

    # Include the trace prefix even if the last blink is exactly search_min.
    start = max(0, search_min - span)
    rng = BDSPXorshift(state)
    rng.jump(start)
    events: deque[tuple[int, int]] = deque(maxlen=len(kinds))
    found = None
    for pos in range(start, search_max):
        if cancellation is not None and pos & 1023 == 0:
            cancellation.check()
        kind = rng.next() & 15
        if kind > 1:
            continue
        events.append((pos, kind))
        if pos < search_min or len(events) != len(kinds) or pos - events[0][0] != span:
            continue
        previous = 0
        for i, (at, blink) in enumerate(events):
            if blink != kinds[i] or (i and at - previous != gaps[i - 1]):
                break
            previous = at
        else:
            if found is not None:
                return None
            found = pos
    if cancellation is not None:
        cancellation.check()
    return found


def seed_distance(
    state: SeedState32,
    fresh: SeedState32,
    *,
    search_min: int = 0,
    search_max: int,
    cancellation: SearchCancellation | None = None,
) -> int | None:
    """Count actual advances to an exact remeasured state in [min, max).

    Both inputs are complete states. A distance of zero is valid. This
    measurement includes any advances during observation and compensation.
    """
    native = _native_function("seed_distance", cancellation)
    if not _valid_window(state, search_min, search_max) or not any(fresh.words):
        return None
    if native is not None:
        result = native(
            *state.seed64_pair, *fresh.seed64_pair, search_min, search_max,
            cancel_token=cancellation.native if cancellation is not None else None,
        )
        if cancellation is not None:
            cancellation.check()
        return result
    rng = BDSPXorshift(state)
    rng.jump(search_min)
    for pos in range(search_min, search_max):
        if cancellation is not None and pos & 1023 == 0:
            cancellation.check()
        if rng.s3 == fresh.s3 and rng.words == fresh.words:
            return pos
        rng.next()
    if cancellation is not None:
        cancellation.check()
    return None


# Only used for known-seed, NPC-free recovery after the exact scan failed.
# The first interval is a timestamp sentinel, not part of the observation.
_RESCUE_BLOCK = 1 << 21
_RESCUE_STRIDE = 4096


@dataclass(frozen=True)
class BlinkEvidence:
    """Only absolute may be used for control. Counts of candidates saturate at two."""

    absolute: int | None
    reason: str
    observed: int
    span: int = 0
    candidates: int = 0
    edit: str = "none"
    edit_at: int | None = None
    double_as_single: int = 0
    single_as_double: int = 0
    type_limit: int = 0
    matched_types: int = 0


def _shapes(gaps: tuple[int, ...]) -> dict[tuple[int, ...], tuple[str, int | None]]:
    """Enumerate one interior timing error, keeping two real blinks at either end.

    Keys are the game's consecutive gaps. edit_at is the zero-based index
    of the affected blink in the longer trace, or of the later observation
    for an isolated gap error. No trimming, time scaling, or free end shifts.
    """
    shapes = {gaps: ("none", None)}
    for i in range(1, len(gaps) - 1):
        head, gap, tail = gaps[:i], gaps[i], gaps[i + 1:]
        for first in range(1, gap):
            shapes[head + (first, gap - first) + tail] = ("missed", i + 1)
        for delta in (-1, 1):
            if gap + delta > 0:
                shapes[head + (gap + delta,) + tail] = ("gap", i + 1)
        if len(tail) >= 2:
            shapes[head + (gap + tail[0],) + tail[1:]] = ("extra", i + 1)
            for delta in (-1, 1):
                if gap + delta > 0 and tail[0] - delta > 0:
                    shapes[head + (gap + delta, tail[0] - delta) + tail[1:]] = ("jitter", i + 1)
    return shapes


def _draw_blinks(state: SeedState32, offset: int, length: int, cancellation: SearchCancellation | None):
    """Generate one bounded block, not an array sized to the user's search range.

    Each lane starts a known number of advances after the previous lane.
    Unsigned 32-bit arithmetic implements BDSPXorshift.next in parallel.
    """
    rng = BDSPXorshift(state)
    rng.jump(offset)
    stride = min(length, _RESCUE_STRIDE)
    lanes = (length + stride - 1) // stride
    seeds = np.empty((lanes, 4), dtype=np.uint32)
    for lane in range(lanes):
        if cancellation is not None and lane % 64 == 0:
            cancellation.check()
        seeds[lane] = rng.words
        rng.jump(stride)
    a, b, c, d = seeds.T.copy()
    values = np.empty((stride, lanes), dtype=np.uint8)
    for step in range(stride):
        if cancellation is not None and step % 256 == 0:
            cancellation.check()
        t = a ^ (a << 11)
        a, b, c, d = b, c, d, t ^ (t >> 8) ^ d ^ (d >> 19)
        values[step] = d & 15
    raw = values.T.ravel()[:length]
    where = np.flatnonzero(raw <= 1)
    return where, raw[where]


def reidentify_resilient(
    state: SeedState32,
    blinks: Sequence[int],
    intervals: Sequence[int],
    *,
    search_min: int,
    search_max: int,
    cancellation: SearchCancellation | None = None,
) -> BlinkEvidence:
    """Recover a known origin only when one timing pattern survives the full window.

    A 7-blink probe is never sufficient here. The first and last gap must be
    exact. Look for one omitted/extra interior blink OR a one-tick error.
    Even a competing trace with dissimilar types vetoes a rescue. Allow a
    limited number of missed second closures, but at most one false double.
    The result is the same zero-based last blink as reidentify_unique;
    callers still compensate for elapsed time after the observation.
    """
    if cancellation is not None:
        cancellation.check()
    count = len(blinks)
    invalid = BlinkEvidence(None, "invalid", count)
    if not _valid_window(state, search_min, search_max) or len(intervals) != count:
        return invalid
    if not LONG_BLINK_COUNT <= count <= 64:
        return replace(invalid, reason="blink_count")
    try:
        kinds = tuple(map(index, blinks))
        gaps = tuple(map(index, intervals[1:]))
    except TypeError:
        return invalid
    span = sum(gaps)
    if min(gaps) < 1 or span > 1024 or any(k not in (0, 1) for k in kinds):
        return invalid
    if span < 3 * (count - 1) or len(set(gaps)) < 3:
        return replace(invalid, reason="weak_timing", span=span)
    shapes = _shapes(gaps)
    winner = None
    for lo in range(search_min, search_max, _RESCUE_BLOCK):
        hi = min(lo + _RESCUE_BLOCK, search_max)
        # Repeat the prefix only; each possible *end* belongs to one block.
        start = max(0, lo - span - 1)
        times, types = _draw_blinks(state, start, hi - start, cancellation)
        for n in (count, count - 1, count + 1):
            size = len(times) - n + 1
            if size <= 0:
                continue
            ends = times[n - 1:]
            # Fast rejection before constructing the complete gap tuples.
            plausible = (
                (ends >= lo - start)
                & (times[1:size + 1] - times[:size] == gaps[0])
                & (ends - times[n - 2:-1] == gaps[-1])
                & (np.abs(ends - times[:size] - span) <= int(n == count))
            )
            for j in np.flatnonzero(plausible):
                if cancellation is not None:
                    cancellation.check()
                shape = tuple(np.diff(times[j:j + n]).tolist())
                if shape not in shapes:
                    continue
                if winner is not None:
                    return BlinkEvidence(None, "ambiguous", count, span, candidates=2)
                edit, at = shapes[shape]
                observed = list(kinds)
                predicted = types[j:j + n].tolist()
                if edit == "missed":
                    predicted.pop(at)
                elif edit == "extra":
                    observed.pop(at)
                missed = sum(x == 1 and y == 0 for x, y in zip(predicted, observed, strict=True))
                false = sum(x == 0 and y == 1 for x, y in zip(predicted, observed, strict=True))
                limit = count // (4 if edit == "none" else 6)
                accepted = missed + false <= limit and false <= 1
                winner = BlinkEvidence(
                    start + int(ends[j]) if accepted else None,
                    "unique" if accepted else "type_conflict", count, span, 1, edit, at,
                    missed, false, limit, len(observed) - missed - false,
                )
    if cancellation is not None:
        cancellation.check()
    return winner or BlinkEvidence(None, "no_match", count, span)
