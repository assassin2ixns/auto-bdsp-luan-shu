"""Bounded, exact BDSP player tracking after a long Pokédex advance.

For NPC=0 only. The normal Project_Xs adapter intentionally still has its
original first-hit semantics. These searches never accept an ambiguous blink
trace, and their working memory is independent of the target advance.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from operator import index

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
