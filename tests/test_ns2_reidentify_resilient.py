"""Known-seed recovery. Synthetic observations only, no user logs or saves."""
from __future__ import annotations

import json
import unittest
from dataclasses import asdict
from itertools import pairwise
from unittest.mock import patch

import numpy as np

from auto_bdsp_rng.rng_core import BDSPXorshift, SeedState32, ns2_reidentify as tracking
from auto_bdsp_rng.rng_core.cancellation import SearchCancellation, SearchCancelled


STATE = SeedState32(0x12345678, 0x9ABCDEF0, 0x12345678, 0x87654321)


def draws(start, length):
    rng = BDSPXorshift(STATE)
    rng.jump(start)
    events = []
    for i in range(length):
        kind = rng.next() & 15
        if kind < 2:
            events.append((i, kind))
    return events


def observation(events):
    return [k for _, k in events], [26102, *(b[0] - a[0] for a, b in pairwise(events))]


def lose_doubles(events, count):
    result = list(events)
    for i, (pos, kind) in enumerate(result):
        if kind and count:
            result[i] = pos, 0
            count -= 1
    assert not count
    return result


def solve(events, lo=0, hi=500):
    return tracking.reidentify_resilient(STATE, *observation(events), search_min=lo, search_max=hi)


class TestResilientPosition(unittest.TestCase):
    def setUp(self):
        self.events = draws(0, 600)

    def test_lanes_match_scalar_even_at_last_u32_position(self):
        for start, length in ((0, 12345), (41_123, 8_192), (2**32 - 10_000, 10_000)):
            offsets, kinds = tracking._draw_blinks(STATE, start, length, None)
            self.assertEqual(list(zip(offsets.tolist(), kinds.tolist())), draws(start, length))

    def test_three_missed_second_closures_do_not_relax_exact_matcher(self):
        observed = lose_doubles(self.events[:12], 3)
        self.assertIsNone(tracking.reidentify_unique(
            STATE, *observation(observed), search_min=0, search_max=500,
        ))
        evidence = solve(observed)
        self.assertEqual(evidence.absolute, 89)
        self.assertEqual(evidence.candidates, 1)
        self.assertEqual(evidence.edit, "none")
        self.assertEqual(evidence.matched_types, 9)
        self.assertEqual(json.loads(json.dumps(asdict(evidence)))["double_as_single"], 3)

    def test_forty_with_one_missed_and_six_missed_halves(self):
        events = self.events[:41]
        del events[24]
        evidence = solve(lose_doubles(events, 6))
        self.assertEqual(evidence.absolute, 366)
        self.assertEqual(evidence.edit, "missed")
        self.assertEqual(evidence.edit_at, 24)
        self.assertEqual(evidence.double_as_single, 6)
        self.assertEqual(evidence.matched_types, 34)

    def test_one_interior_event_edit_only(self):
        events = self.events[:13]
        missing = events[:4] + events[5:]
        extra = events[:4] + [(55, 0)] + events[4:]
        jitter = events[:4] + [(58, 0)] + events[5:]
        step = events[:4] + [(pos + 1, kind) for pos, kind in events[4:]]
        for observed, expected in ((missing, "missed"), (extra, "extra"), (jitter, "jitter"), (step, "gap")):
            with self.subTest(expected):
                evidence = solve(observed)
                self.assertEqual(evidence.edit, expected)
                self.assertEqual(evidence.absolute, 91)
        self.assertIsNone(solve(extra[:7] + extra[8:]).absolute)
        self.assertIsNone(solve(events[:-1] + [(92, 0)]).absolute)

    def test_weak_short_dense_invalid_and_conflicting_evidence_is_not_a_lock(self):
        self.assertEqual(solve(self.events[:7]).reason, "blink_count")
        self.assertEqual(solve([(i, i % 2) for i in range(12)]).reason, "weak_timing")
        self.assertEqual(solve(lose_doubles(self.events[:12], 4)).reason, "type_conflict")
        self.assertIsNone(solve([(17, 1), (38, 1)] + self.events[2:12]).absolute)
        for invalid in (
            [(0, 3)] + self.events[1:12], [(0, 0)] * 12,
            self.events[:11] + [(2048, 1)], self.events[:11] + [(90.1, 1)],
        ):
            self.assertEqual(solve(invalid).reason, "invalid")

    def test_complete_window_and_block_boundary(self):
        observed = lose_doubles(self.events[:12], 3)
        with patch.object(tracking, "_RESCUE_BLOCK", 89):
            self.assertEqual(solve(observed, 0, 120).absolute, 89)
            self.assertEqual(solve(observed, 89, 90).absolute, 89)
            self.assertIsNone(solve(observed, 0, 89).absolute)
            self.assertIsNone(solve(observed, 90, 200).absolute)

    def test_two_possible_timing_patterns_refuse_even_if_types_favor_one(self):
        positions, kinds = map(np.array, zip(*self.events[:12]))
        data = np.concatenate((positions, positions + 200)), np.concatenate((kinds, 1 - kinds))
        with patch.object(tracking, "_draw_blinks", return_value=data):
            evidence = solve(lose_doubles(self.events[:12], 2))
            self.assertIsNone(evidence.absolute)
            self.assertEqual(evidence.reason, "ambiguous")
            self.assertEqual(evidence.candidates, 2)

    def test_cancellation_after_initial_scan_started(self):
        token = SearchCancellation()
        with patch.object(token, "check", side_effect=[None, SearchCancelled("cancelled")]):
            with self.assertRaises(SearchCancelled):
                tracking.reidentify_resilient(
                    STATE, *observation(self.events[:12]), search_min=0, search_max=5000,
                    cancellation=token,
                )
