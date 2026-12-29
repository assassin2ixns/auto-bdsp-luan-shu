"""Lab 3 P1 regression tests use anonymized motion data and synthetic encounters."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from auto_bdsp_rng.automation.auto_rng.dex_planner import DexPlanner
from auto_bdsp_rng.automation.auto_rng.models import AutoRngPhase, ReverseLookupResult, ShinyCheckResult
from tests.test_ns2_dex_planner import plan, run, STICKS
from tests.test_ns2_workflow import make_runner, ROOT


def probe(planner, distance=3854, actual=2243, elapsed=25.45, correction=57.99, verified=True):
    batch = plan(planner, STICKS, distance, blink_floor=131, fast_tail=True)
    assert batch.mode == "sinnoh" and batch.checks == 7
    planner.observe(batch, actual, elapsed, correction_seconds=correction, first_check=verified)
    return batch


def test_same_session_two_targets_replay():
    planner = DexPlanner()
    for distance, actual, seconds, cost, floor, old, new in [
        (3220, 1938, 24.75, 55.81, 143, 2, 3),
        (3854, 2243, 25.45, 57.99, 131, 3, 5),
    ]:
        planner.begin_target()
        batch = probe(planner, distance, actual, seconds, cost)
        assert batch.count == (10 if distance == 3220 else 12)
        remaining = distance-actual
        assert plan(planner, STICKS, remaining, blink_floor=floor).count == old
        short = plan(planner, STICKS, remaining, blink_floor=floor, fast_tail=True)
        assert short.count == new and short.tail_step == 2 and short.mode == "sinnoh"
        assert short.guard + short.reserve <= remaining and short.reserve >= max(180, floor)
        assert short.expected < short.guard and not short.switch and short.checks == 7
        assert "同局实测" in short.summary
        assert short.text.count("WAIT 300\n") == new and run(short.text)
        planner.observe(short, short.expected+60, 23., correction_seconds=61.)
        assert plan(planner, STICKS, 677, blink_floor=floor, fast_tail=True).wait_only


@pytest.mark.parametrize("condition", ["reset", "discard", "bad_check", "sparse", "slow", "no_seed", "switch", "cap"])
def test_never_borrow_evidence(condition):
    planner = DexPlanner()
    batch = probe(planner, actual=1500 if condition == "sparse" else 2243,
                  correction=150 if condition == "slow" else 58, verified=condition != "bad_check")
    if condition == "reset":
        planner.begin_target(tail_steps=1)
    if condition == "discard":
        planner.discard(batch)
    opts = dict(blink_floor=0 if condition == "no_seed" else 140, switch=condition == "switch",
                cap=1000 if condition == "cap" else 800000)
    control = plan(planner, STICKS, 1611, **opts)
    assert plan(planner, STICKS, 1611, fast_tail=True, **opts) == control


def encounter(outcome, *, infinite=True):
    runner, events, inputs = make_runner(
        60, loop_mode="infinite" if infinite else "single", shiny_threshold_seconds=4,
        auto_reverse=True, reverse_script_path=ROOT / "reverse.txt")
    clock, observed, calls = [0.0], [], []

    def service(*_):
        calls.append(True)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    runner.services = replace(
        runner.services, monotonic=lambda: clock[0], sleep=lambda t: clock.__setitem__(0, clock[0]+t),
        run_hit_script_with_shiny_check=lambda *args: ShinyCheckResult(is_shiny=False, interval_seconds=2.1),
        record_delay_observation=observed.append, run_reverse_lookup=service)
    progress = runner.run(max_steps=15)
    assert calls == [True] and inputs == []
    return progress.phase, observed, events


@pytest.mark.parametrize("bad", [
    RuntimeError("capture interrupted"), None,
    ReverseLookupResult(stats_recognized=False, search_performed=False, attempts=10),
    ReverseLookupResult(stats_recognized=True, search_performed=True, attempts=5),
    ReverseLookupResult((SimpleNamespace(shiny=0), SimpleNamespace(shiny=1)), (95, 96), True, True, 2),
    ReverseLookupResult((), (97,), False, False, 2),
])
def test_failed_lookup_never_reloads_or_changes_delay(bad):
    phase, observed, events = encounter(bad)
    assert phase == AutoRngPhase.FAILED and not observed
    assert sum(e["event"] == "reverse.paused" for e in events) == 1


def test_valid_reverse_still_trains_delay():
    result = ReverseLookupResult((SimpleNamespace(shiny=0),), (95,), True, True, 2)
    phase, observed, _ = encounter(result, infinite=False)
    assert phase == AutoRngPhase.COMPLETED and observed == [(95,)]
