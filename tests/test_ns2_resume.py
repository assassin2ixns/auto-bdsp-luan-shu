"""Offline replays, with no saved game, controller, camera, or user logs."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from auto_bdsp_rng.automation.auto_rng.dex_planner import ADAPTIVE_NAME
from auto_bdsp_rng.automation.auto_rng.models import AutoRngConfig, AutoRngPhase as Phase, AutoRngSeedResult
from auto_bdsp_rng.automation.auto_rng.ns2_resume import ResumeJournal, capture_with_watchdog
from auto_bdsp_rng.automation.auto_rng.ns2_trace import Ns2Trace
from auto_bdsp_rng.automation.auto_rng.runner import AutoRngRunner, AutoRngServices
from auto_bdsp_rng.rng_core import SeedState32

ROOT = Path(__file__).resolve().parents[1] / "script"
STATE = SeedState32(11, 43, 31, 83)


def rig(tmp_path, *, number=260000, **kwargs):
    events, inputs = [], []
    journal = ResumeJournal(tmp_path/"checkpoint.json", "task")
    candidate = SimpleNamespace(advances=number, pid=7, ec=41, height=255)
    clock = [0.0]

    def wait(dt):
        clock[0] += dt

    def search(seed, lead, nature):
        return [] if nature is None else [candidate]

    def play(script, name):
        inputs.append((script, name))
        wait(40)

    cfg = AutoRngConfig(script_dir=ROOT, advance_script_path=ROOT/ADAPTIVE_NAME,
                        seed_script_path=ROOT/"BDSP测种.txt", hit_script_path=ROOT/"玫瑰公园.txt",
                        sync_mode=1, sync_nature="固执", has_body_filters=True,
                        fixed_delay=96, start_phase=Phase.CAPTURE_SEED, max_advances=6000000, **kwargs)
    service = AutoRngServices(
        trace=Ns2Trace("sim", lambda line: events.append(json.loads(line))),
        allow_checked=True, journal=journal, search_sync=search, run_script_text=play,
        capture_seed=lambda: AutoRngSeedResult(STATE),
        sleep=wait, monotonic=lambda: clock[0],
    )
    return cfg, service, inputs, events


def test_active_repair_without_restarting_or_losing_target(tmp_path):
    cfg, service, inputs, events = rig(tmp_path, loop_mode="infinite")
    samples = []

    def read(seed):
        samples.append(seed.checked_blinks)
        if seed.checked_blinks < 40:
            raise ValueError("no unique")
        return AutoRngSeedResult(STATE, current_advances=37800)

    runner = AutoRngRunner(cfg, services=replace(service, reidentify=read))
    assert runner.run(max_steps=5).phase == Phase.DECIDE_ADVANCE
    assert samples == [12, 12, 40]
    item = service.journal.read()
    assert item.current == 37800 and item.sync and item.desired and item.target == 260000
    assert len(inputs) == 1 and inputs[0][1] == ADAPTIVE_NAME
    assert sum(e["event"] == "lead.committed" for e in events) == 1
    assert any(e["event"] == "position.recovered" for e in events)


def test_failure_then_new_worker_same_game_does_not_swap_twice(tmp_path):
    cfg, service, inputs, events = rig(tmp_path, loop_mode="infinite")

    def bad(seed):
        raise ValueError("unverified")

    first = AutoRngRunner(cfg, services=replace(service, reidentify=bad))
    assert first.run().phase == Phase.FAILED
    item = service.journal.read()
    assert item.sync and item.desired and item.phase == "tracking"
    assert len(inputs) == 1 and "$精灵切换开关 = 1" in inputs[0][0]

    def verify(seed):
        assert seed.seed == STATE and seed.checked_blinks == 12
        return AutoRngSeedResult(STATE, current_advances=38009)

    for start in (Phase.RUN_SEED_SCRIPT, Phase.REIDENTIFY, Phase.CAPTURE_SEED):
        restored = AutoRngRunner(replace(cfg, start_phase=start, fixed_delay=101),
                                 services=replace(service, resume=item, reidentify=verify))
        assert restored.run(max_steps=4).phase == Phase.REIDENTIFY
        assert inputs[-1][1] == ADAPTIVE_NAME and "$精灵切换开关 = 0" in inputs[-1][0]
        assert restored.progress.locked_target.used_delay == 96
    assert sum(e["event"] == "lead.committed" for e in events) == 1
    assert len(inputs) == 4


@pytest.mark.parametrize("case", ["cancelled", "stop", "error"])
def test_uncertain_swap_cannot_auto_commit_or_replay(tmp_path, case):
    cfg, service, _, events = rig(tmp_path)

    def broken(*_):
        assert service.journal.read().phase == "switching"
        if case == "error":
            raise RuntimeError("USB gone")
        if case == "stop":
            runner.stop()
        return SimpleNamespace(status="CANCELLED", exit_code=130)

    runner = AutoRngRunner(cfg, services=replace(service, run_script_text=broken))
    if case == "stop":
        runner.run()
    else:
        with pytest.raises(RuntimeError):
            runner.run()
    item = service.journal.read()
    assert item.phase == "switching" and not item.sync
    assert not any(e["event"] == "lead.committed" for e in events)
    with pytest.raises(RuntimeError):
        AutoRngRunner(cfg, services=replace(service, resume=item)).run()


@pytest.mark.parametrize("case", ["miss", "pid", "ec", "branch", "seed", "exact_trigger"])
def test_never_accept_an_unrelated_candidate_or_reset_in_infinite_loop(tmp_path, case):
    cfg, service, inputs, _ = rig(tmp_path, loop_mode="infinite")
    AutoRngRunner(cfg, services=service).run(max_steps=4)
    item = service.journal.read()
    def verify(seed):
        return AutoRngSeedResult(SeedState32(1,2,3,4) if case == "seed" else STATE,
                                  current_advances={"miss": 300000, "exact_trigger": 259844}.get(case, 38009))
    if case in {"pid", "ec", "branch"}:
        item = replace(item, **({"desired": False} if case == "branch" else {case: 12345}))
    runner = AutoRngRunner(cfg, services=replace(service, resume=item, reidentify=verify))
    assert runner.run().phase == Phase.FAILED
    assert len(inputs) == 1


def test_seal_hit_and_quiet_wait_even_on_exception(tmp_path):
    cfg, service, inputs, events = rig(tmp_path, number=683, max_wait_frames=600)
    calls = []

    def fail(*args):
        assert service.journal.read().phase == "hit"
        assert calls[-1] == 0
        raise RuntimeError("after submit")

    runner = AutoRngRunner(replace(cfg, sync_mode=2), services=replace(
        service, wait_keep_awake=calls.append, run_script_text=fail))
    with pytest.raises(RuntimeError, match="after submit"):
        runner.run()
    assert len(calls) > 500 and max(calls) > 530
    with pytest.raises(RuntimeError, match="不能自动恢复"):
        AutoRngRunner(cfg, services=replace(service, resume=service.journal.read())).run()


def test_check_progress_even_without_changing_frames(tmp_path):
    now = [1000.0]
    def fake(config, should_stop, progress_callback):
        now[0] += 110
        progress_callback(1, config.blink_count)
        now[0] += 110
        assert not should_stop()
        now[0] += 12
        should_stop()
    with pytest.raises(TimeoutError):
        capture_with_watchdog(fake, SimpleNamespace(blink_count=12), trace=Ns2Trace(),
                               should_stop=lambda: False, progress_callback=lambda *_: None, clock=lambda: now[0])


def test_initial_capture_retry_is_in_place(tmp_path):
    cfg, service, inputs, _ = rig(tmp_path)
    def failure():
        raise ValueError("measurement")
    runner = AutoRngRunner(cfg, services=replace(service, capture_seed=failure, capture_full_seed=service.capture_seed))
    assert runner.run(max_steps=2).phase == Phase.SEARCH_TARGET
    assert not inputs


def test_corrupt_checkpoint_is_not_treated_as_empty(tmp_path):
    _, service, _, _ = rig(tmp_path)
    service.journal.path.write_text('{"seed": 1}', encoding="utf-8")
    with pytest.raises(ValueError):
        service.journal.read()


def test_no_checkpoint_from_position_still_uses_park_validation(tmp_path):
    cfg, service, inputs, _ = rig(tmp_path)
    counts = []
    def check(seed):
        counts.append(seed.checked_blinks)
        raise ValueError("no position")
    runner = AutoRngRunner(replace(cfg, start_phase=Phase.REIDENTIFY),
                           services=replace(service, current_seed=service.capture_seed, reidentify=check))
    assert runner.run().phase == Phase.FAILED
    assert counts == [12, 12, 40] and not inputs


def test_interruption_before_tail_position_spends_one_step(tmp_path):
    cfg, service, inputs, _ = rig(tmp_path, number=3500)
    runner = AutoRngRunner(cfg, services=service)
    assert runner.run(max_steps=4).phase == Phase.REIDENTIFY
    assert len(inputs) == 1 and service.journal.read().tail_steps == 1


def test_bad_sync_input_stops_before_controller(tmp_path):
    cfg, service, inputs, _ = rig(tmp_path)
    with pytest.raises(ValueError, match="真实性格"):
        AutoRngRunner(replace(cfg, sync_nature=""), services=service).run()
    assert not inputs and not service.journal.path.exists()
