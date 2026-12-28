"""Exercise the actual native EasyCon compiler and generated input streams."""
from pathlib import Path

import pytest

from auto_bdsp_rng.automation.auto_rng.dex_planner import (
    ADAPTIVE_NAME,
    FAST_NAME,
    STICKS_NAME,
    DexPlan,
    DexPlanner,
    is_dex_script,
)
from auto_bdsp_rng.automation.auto_rng.scripts import (
    DEFAULT_ADVANCE_SCRIPT_NAME,
    prepare_advance_script_text,
    read_advance_script_offset,
)
from auto_bdsp_rng.automation.easycon.native.engine import EasyConScriptEngine

SCRIPTS = Path(__file__).resolve().parents[1] / "script"
STOCK = SCRIPTS / DEFAULT_ADVANCE_SCRIPT_NAME
NATIONAL = SCRIPTS / ADAPTIVE_NAME
PAIR = SCRIPTS / FAST_NAME
STICKS = SCRIPTS / STICKS_NAME


class Pad:
    def __init__(self):
        self.events = []

    def click_buttons(self, key, duration_ms, cancel_event=None):
        self.events.append((key, duration_ms))

    def press_buttons(self, key):
        self.events.append(("press", key))

    def release_buttons(self, key):
        self.events.append(("release", key))

    def wait(self, milliseconds, cancel_event=None):
        self.events.append(("wait", milliseconds))

    def set_stick(self, key, x, y):
        self.events.append((key, x, y))

    def click_stick(self, key, x, y, duration, cancel_event=None):
        self.events.append((key, x, y, duration))

    def print(self, message, newline=True):
        pass


def run(text):
    pad = Pad()
    EasyConScriptEngine().compile(text).run(gamepad=pad, waiter=pad, output=pad)
    return pad.events


def plan(planner, path=NATIONAL, distance=4_000_000, **kwargs) -> DexPlan:
    result = planner.plan(path, path.read_text(encoding="utf-8"), distance, **kwargs)
    assert result is not None
    return result


def observe(planner, batch, gain, correction=101.7):
    net = 180 + batch.count * gain
    period = {"pair": 2 * batch.stick_ms / 1000, "sticks": batch.stick_ms / 1000 + .2, "tap": .35}
    elapsed = 16 + batch.count * period.get(batch.mode, 4.2)
    return planner.observe(batch, net + round(correction / 1.018), elapsed, correction_seconds=correction)


@pytest.mark.parametrize("path", [NATIONAL, PAIR, STICKS])
def test_registration_requires_explicit_runner_and_valid_sibling(path, tmp_path):
    marker = path.read_text(encoding="utf-8")
    assert is_dex_script(path)
    assert is_dex_script(str(path))
    assert not is_dex_script("")
    assert not is_dex_script(None)
    assert not is_dex_script(STOCK)
    assert read_advance_script_offset(path) == 300
    assert run(marker) == []
    prepared = prepare_advance_script_text(marker, 5_000_000)
    assert run(prepared) == []
    planner = DexPlanner()
    assert planner.plan(STOCK, marker, 1000) is None
    assert planner.plan(tmp_path / "custom.txt", marker, 1000) is None
    assert planner.plan(str(path), prepared, 10_000).mode == "tap"
    for bad in (marker + "\nA\n", marker.replace("NS2-DEX-1", "v2"), STOCK.read_text(encoding="utf-8")):
        with pytest.raises(ValueError, match="模板"):
            planner.plan(path, bad, 1_000)
    with pytest.raises(ValueError, match="原版"):
        planner.plan(tmp_path / path.name, marker, 10_000)
    stock = STOCK.read_text(encoding="utf-8")
    base = tmp_path / STOCK.name
    base.write_text(stock.replace("WAIT 200", "WAIT 150"), encoding="utf-8")
    with pytest.raises(ValueError, match="原版"):
        planner.plan(tmp_path / path.name, marker, 10_000)
    modified = stock.replace("RIGHT  # 根据个人情况", "DOWN  # 根据个人情况")
    base.write_text(modified, encoding="utf-8-sig")
    batch = planner.plan(tmp_path / path.name, marker, 2_000)
    events = run(batch.text)
    assert events[events.index(("release", "PLUS")) + 2] == ("DOWN", 50)
    assert base.read_text(encoding="utf-8-sig") == modified


def test_national_calibration_switch_once_and_reset_every_100():
    planner = DexPlanner()
    first = plan(planner, switch=True)
    assert first.probe and first.count == 12 and first.expected == 90_180
    events = run(first.text)
    assert events.count(("RIGHT", 4000)) == 12
    clicked = [e[0] for e in events if e[1] == 50 and e[0] != "wait"]
    assert clicked[1:16] == ["X", "RIGHT", "A", "DOWN", "A", *["UP"] * 4, "A", "UP", "A", "B", "LEFT", "B"]
    assert "90,180" in first.summary and "800,000" in first.summary
    report = observe(planner, first, 7400)
    assert "7400.0" in report and "帧/秒" in report
    second = plan(planner)
    assert second.probe and second.count == 64
    assert ("DOWN", 50) not in run(second.text)
    observe(planner, second, 7400)
    regular = plan(planner, cap=2_000_000)
    assert not regular.probe and 200 < regular.count < 300
    assert regular.expected == 180 + 7400 * regular.count <= 2_000_000
    events = run(regular.text)
    assert events.count(("RIGHT", 4000)) == regular.count
    assert events.count(("B", 50)) == 2 + (regular.count - 1) // 100
    assert events.count(("wait", 5000)) == (regular.count - 1) // 100
    assert "重新试翻" in observe(planner, regular, 5_000)
    assert plan(planner).probe and plan(planner).count <= 64
    planner.discard(regular)
    assert plan(planner).count == 12


def test_fast_pairs_neutralize_each_block_and_reprobe_on_cadence_change():
    planner = DexPlanner()
    first = plan(planner, PAIR)
    assert first.probe and first.count == 256 and first.expected == 76_980
    assert first.stick_ms == 80
    report = observe(planner, first, 300)
    assert "300.0" in report and "退回" not in report
    second = plan(planner, PAIR)
    assert second.probe and second.count == 1250
    events = run(second.text)
    sticks = [e for e in events if e[0] == "LS"]
    assert sticks.count(("LS", 128, 128)) == 2 and sticks[-1] == ("LS", 128, 128)
    assert [e for e in sticks if e[1] != 128] == [("LS", 255, 128), ("LS", 0, 128)] * second.count
    assert events.count(("wait", 80)) == second.count * 2 and ("RIGHT", 4000) not in events
    assert events.count(("wait", 5000)) == 1
    observe(planner, second, 300)
    third = plan(planner, PAIR)
    assert not third.probe and third.count > second.count and third.expected <= 800_000
    marker = PAIR.read_text(encoding="utf-8")
    changed = planner.plan(PAIR, marker.replace("= 80", "= 51"), 1_000_000)
    assert changed.count == 256 and changed.stick_ms == 51
    for bad in (39, 101):
        with pytest.raises(ValueError, match="双页毫秒"):
            planner.plan(PAIR, marker.replace("= 80", f"= {bad}"), 1_000_000)


@pytest.mark.parametrize("failure", ["discard", "slow", "drift", "outlier", "invalid"])
def test_unreliable_pairs_fall_back_to_a_small_national_probe(failure):
    planner = DexPlanner()
    first = plan(planner, PAIR)
    if failure == "discard":
        planner.discard(first)
    elif failure == "invalid":
        planner.observe(first, first.expected, 0)
    elif failure == "drift":
        observe(planner, first, 300)
        assert "退回" in observe(planner, plan(planner, PAIR), 430)
    else:
        assert "退回" in observe(planner, first, 130 if failure == "slow" else 900)
    recovery = plan(planner, PAIR)
    assert recovery.mode == "national" and recovery.probe and recovery.count == 12


def test_stalled_game_does_not_provoke_endless_retries():
    planner = DexPlanner()
    for _ in range(2):
        planner.observe(plan(planner), 57, 65)
    with pytest.raises(ValueError, match="连续两段"):
        plan(planner)


def test_tail_modes_preserve_zone_and_respond_to_slow_corrections():
    planner = DexPlanner()
    wait = plan(planner, distance=400)
    assert wait.wait_only and not wait.text
    switch = plan(planner, distance=400, switch=True)
    assert not switch.wait_only and switch.mode == "switch"
    assert run(switch.text).count(("X", 50)) == 1
    with pytest.raises(ValueError, match="换位"):
        plan(planner, distance=170, switch=True)
    opening = plan(planner, distance=500)
    assert opening.mode == "open" and not opening.wait_only
    events = run(opening.text)
    assert events.count(("B", 50)) == 2 and events.count(("X", 50)) == 1
    small = plan(planner, PAIR, 2_350)
    assert small.mode == "tap" and small.count > 4
    assert [e[0] for e in run(small.text) if e[0] in {"RIGHT", "LEFT"}][:-1] == [
        "RIGHT" if i % 2 == 0 else "LEFT" for i in range(small.count)
    ]
    assert "180.0" in observe(planner, small, 180, correction=210)
    assert plan(planner, distance=2_350).reserve > small.reserve
    assert plan(planner, distance=500).wait_only


@pytest.mark.parametrize("path", [NATIONAL, PAIR, STICKS])
def test_batch_expectations_leave_room_across_distances(path):
    planner = DexPlanner()
    for phase in range(3):
        for distance in [*range(180, 2_500, 93), 5_500, 11_620, 23_900, 100_000, 4_000_000, 25_000_000]:
            for switch in (False, True):
                batch = plan(planner, path, distance, switch=switch)
                assert 0 <= batch.expected <= min(batch.cap, distance - batch.reserve)
                assert batch.switch == switch
                assert not switch or not batch.wait_only
        if phase < 2:
            observe(planner, plan(planner, path), 300 if path == PAIR else 7500)
            observe(planner, plan(planner, path, 2_350), 180)


def test_sticks_match_upstream_pulses_and_center_before_reopening():
    planner = DexPlanner()
    first = plan(planner, STICKS)
    assert first.mode == "sticks" and first.stick_ms == 2200
    assert first.count == 12 and first.expected == 90_180
    assert "双摇杆" in first.summary and "2200 ms" in first.summary
    assert "退回" not in observe(planner, first, 7500)
    second = plan(planner, STICKS)
    assert second.count == 64
    events = run(second.text)
    pulse = [("RS", 255, 128), ("LS", 255, 128), ("wait", 2200), ("DOWN", 50), ("wait", 150)]
    center = [("RS", 128, 128), ("LS", 128, 128)]
    reopen = [("LS", 128, 255, 200), ("wait", 200), ("B", 200), ("wait", 1000), ("A", 500)]
    i = events.index(pulse[0])
    moves = pulse * 50 + center + reopen + pulse * 14 + center
    assert events[i:i + len(moves)] == moves
    assert events[i + len(moves):][:4] == [("wait", 2000), ("B", 50), ("wait", 2000), ("B", 50)]
    assert "退回" not in observe(planner, second, 7500)
    normal = plan(planner, STICKS)
    assert normal.count > 64 and not normal.probe
    marker = STICKS.read_text(encoding="utf-8")
    adjusted = planner.plan(STICKS, marker.replace("= 2200", "= 2500"), 1_000_000)
    assert adjusted.count == 12 and adjusted.stick_ms == 2500
    for invalid in (1999, 4001):
        with pytest.raises(ValueError, match="双摇杆毫秒"):
            planner.plan(STICKS, marker.replace("= 2200", f"= {invalid}"), 1_000_000)


@pytest.mark.parametrize("failure", ["discard", "slow", "drift", "outlier"])
def test_sticks_revert_to_national_on_failed_calibration(failure):
    planner = DexPlanner()
    first = plan(planner, STICKS)
    if failure == "discard":
        planner.discard(first)
    elif failure == "drift":
        observe(planner, first, 7500)
        assert "退回" in observe(planner, plan(planner, STICKS), 5000)
    else:
        assert "退回" in observe(planner, first, 3000 if failure == "slow" else 25_000)
    recovery = plan(planner, STICKS)
    assert recovery.mode == "national" and recovery.probe and recovery.count == 12
    assert recovery.stick_ms == 0 and run(recovery.text).count(("RIGHT", 4000)) == 12
