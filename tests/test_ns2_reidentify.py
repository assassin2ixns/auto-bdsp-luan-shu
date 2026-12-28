"""Synthetic NPC-free traces, never user captures."""
from __future__ import annotations

from itertools import pairwise
from threading import Timer

import pytest

from auto_bdsp_rng.rng_core import BDSPXorshift, SeedState32, ns2_reidentify as tracking
from auto_bdsp_rng.rng_core.cancellation import SearchCancellation, SearchCancelled


SEED = SeedState32(0x12345678, 0x9ABCDEF0, 0x12345678, 0x87654321)


@pytest.fixture(autouse=True, params=["python", "native"])
def backend(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(tracking, "_native", None)
    elif not hasattr(tracking._native, "reidentify_unique"):
        pytest.skip("updated C++ module not built")
    return request.param


def _events(start: int, count: int = 12) -> list[tuple[int, int]]:
    rng = BDSPXorshift(SEED)
    # Check the production jump path against sequential draws on small cases.
    if start < 100_000:
        rng.advance(start)
    else:
        rng.jump(start)
    events = []
    while len(events) < count:
        value = rng.next() & 15
        if value <= 1:
            events.append((start, value))
        start += 1
    return events


def _trace(events):
    return [kind for _, kind in events], [8000, *(b[0] - a[0] for a, b in pairwise(events))]


@pytest.mark.parametrize("start", [0, 34567, 4_200_000, 1_567_890_123])
def test_window_uses_zero_based_last_blink_and_keeps_prefix(start):
    events = _events(start)
    last = events[-1][0]
    types, raw = _trace(events)
    assert tracking.reidentify_unique(
        SEED, types, raw, search_min=last, search_max=last + 1, cancellation=SearchCancellation()
    ) == last
    assert tracking.reidentify_unique(SEED, types, raw, search_min=start, search_max=last) is None
    assert tracking.reidentify_unique(SEED, types, raw, search_min=last + 1, search_max=last + 800) is None
    assert tracking.reidentify_unique(SEED, types, raw, search_min=start, search_max=last + 800) == last


def test_matches_project_xs_index_convention():
    from auto_bdsp_rng.blink_detection.project_xs import _load_module

    events = _events(5100)
    types, raw = _trace(events)
    vendor_rng = _load_module("xorshift").Xorshift(*SEED.words)
    _, last = _load_module("rngtool").reidentiy_by_intervals(
        vendor_rng, raw, npc=0, search_min=5000, search_max=6000, return_advance=True
    )
    assert tracking.reidentify_unique(SEED, types, raw, search_min=5000, search_max=6000) == last


def test_type_mismatch_extra_blink_and_redistributed_gaps_rejected():
    events = _events(1940, count=13)
    types, raw = _trace(events)
    assert tracking.reidentify_unique(SEED, types, raw, search_min=1930, search_max=3000) == events[-1][0]
    for at in [0, 7, 12]:
        wrong = types.copy()
        wrong[at] ^= 1
        assert tracking.reidentify_unique(SEED, wrong, raw, search_min=1930, search_max=3000) is None
    missing = events[:3] + events[4:]
    assert tracking.reidentify_unique(SEED, *_trace(missing), search_min=1930, search_max=3000) is None
    gap = next(i for i in range(2, len(raw)) if raw[i] > 1)
    raw[gap] -= 1
    raw[gap - 1] += 1
    assert tracking.reidentify_unique(SEED, types, raw, search_min=1930, search_max=3000) is None


def test_ambiguous_overlapping_traces_are_not_accepted():
    # This synthetic state starts with at least 13 consecutive single blinks.
    state = SeedState32(0, 0, 0, 1 << 31)
    types, raw = [0] * 12, [0] + [1] * 11
    assert tracking.reidentify_unique(state, types, raw, search_min=0, search_max=12) == 11
    assert tracking.reidentify_unique(state, types, raw, search_min=0, search_max=13) is None


def test_short_probe_requires_opt_in_and_bounded_search():
    events = _events(1500, count=7)
    args = SEED, *_trace(events)
    assert tracking.reidentify_unique(*args, search_min=1000, search_max=101_000) is None
    assert tracking.reidentify_unique(*args, search_min=1000, search_max=101_000, min_blinks=7) == events[-1][0]
    assert tracking.reidentify_unique(*args, search_min=1000, search_max=101_001, min_blinks=7) is None
    assert tracking.reidentify_unique(*args, search_min=1000, search_max=101_000, min_blinks=6) is None


def test_invalid_observations_fail_closed():
    types, raw = _trace(_events(800))
    for k, g in (
        (types, raw[1:]), (types[:-1], raw[:-1]), (types, [0, 0] + raw[2:]),
        (types, [0, -1] + raw[2:]), (types, [0, 2.5] + raw[2:]), ([2] + types[1:], raw),
    ):
        assert tracking.reidentify_unique(SEED, k, g, search_min=0, search_max=2000) is None


@pytest.mark.parametrize("lo, hi", [(-1, 10), (4, 4), (100, 20), (0, 2**32 + 1)])
def test_bad_bounds(lo, hi):
    assert tracking.seed_distance(SEED, SEED, search_min=lo, search_max=hi) is None
    assert tracking.reidentify_unique(SEED, *_trace(_events(0)), search_min=lo, search_max=hi) is None


def test_distance_requires_all_words_and_distinguishes_zero_from_missing():
    assert tracking.seed_distance(SEED, SEED, search_max=1) == 0
    assert tracking.seed_distance(SEED, SEED, search_min=1, search_max=30) is None
    zero = SeedState32(0, 0, 0, 0)
    assert tracking.seed_distance(zero, zero, search_max=1) is None
    same_last = SeedState32(0, 0, 0, SEED.s3)
    assert tracking.seed_distance(SEED, same_last, search_max=100) is None
    rng = BDSPXorshift(SEED)
    rng.advance(4097)
    fresh = SeedState32.from_words(rng.words)
    assert tracking.seed_distance(SEED, fresh, search_min=2880, search_max=4098) == 4097
    assert tracking.seed_distance(SEED, fresh, search_min=2880, search_max=4097) is None
    rng = BDSPXorshift(SEED)
    rng.jump(2**32 - 1)
    assert tracking.seed_distance(
        SEED, SeedState32.from_words(rng.words), search_min=2**32 - 12, search_max=2**32
    ) == 2**32 - 1


@pytest.mark.parametrize("mode", ["blink", "distance"])
def test_cancellation_stops_search_even_after_one_blink_match(mode):
    token = SearchCancellation()
    types, raw = _trace(_events(670))
    timer = Timer(0.015, token.cancel)
    timer.start()
    try:
        with pytest.raises(SearchCancelled):
            if mode == "blink":
                tracking.reidentify_unique(
                    SEED, types, raw, search_min=0, search_max=2**31, cancellation=token
                )
            else:
                tracking.seed_distance(SEED, SEED, search_min=1, search_max=2**31, cancellation=token)
        assert token.is_cancelled()
        with pytest.raises(SearchCancelled):
            tracking.seed_distance(SEED, SEED, search_max=1, cancellation=token)
    finally:
        timer.cancel()
        timer.join()
