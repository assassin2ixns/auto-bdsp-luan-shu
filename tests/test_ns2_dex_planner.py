"""Exercise the actual native EasyCon compiler and generated input streams."""
from pathlib import Path

import pytest

from auto_bdsp_rng.automation.auto_rng.dex_planner import (
    ADAPTIVE_NAME,
    FAST_NAME,
    STICKS_NAME,
    blink_reserve,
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
    net = (180 if batch.mode == "sinnoh" else 50) + batch.count * gain
    period = {"pair": 2 * batch.stick_ms / 1000, "sticks": batch.stick_ms / 1000 + .2, "tap": .35, "sinnoh": .35}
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
    assert planner.plan(str(path), prepared, 10_000).mode == "sinnoh_hold"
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
    assert first.probe and first.count == 12 and first.expected == 36_866 and first.guard == 132_280 and first.checks == 12
    events = run(first.text)
    assert events.count(("RIGHT", 4000)) == 12
    clicked = [e[0] for e in events if e[1] == 50 and e[0] != "wait"]
    assert clicked[1:16] == ["X", "RIGHT", "A", "DOWN", "A", *["UP"] * 4, "A", "UP", "A", "B", "LEFT", "B"]
    assert "36,866" in first.summary and "800,000" in first.summary
    report = observe(planner, first, 7400)
    assert "7400.0" in report and "帧/秒" in report
    second = plan(planner)
    assert second.probe and second.count == 64
    assert ("DOWN", 50) not in run(second.text)
    observe(planner, second, 7400)
    regular = plan(planner, cap=2_000_000)
    assert not regular.probe and 200 < regular.count < 300
    assert regular.expected == 50 + 7400 * regular.count <= 2_000_000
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
    assert first.probe and first.count == 256 and first.expected == 76_850
    assert first.stick_ms == 80
    report = observe(planner, first, 300)
    assert "300.0" in report and "退回" not in report
    assert plan(planner, PAIR).count == 1142  # 800k guard binds
    second = plan(planner, PAIR, cap=2_000_000)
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
        assert "退回" in observe(planner, first, 100 if failure == "slow" else 900)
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
    assert opening.wait_only and not opening.text
    small = plan(planner, PAIR, 2_350)
    assert small.mode == "sinnoh" and small.count == 6
    keys = [e[0] for e in run(small.text) if e[0] in {"L", "RIGHT", "LEFT"}]
    assert keys == ["L", *(["RIGHT"] * 3), *(["LEFT"] * 3), "L", "RIGHT"]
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
                assert batch.expected <= batch.guard <= min(batch.cap, distance - batch.reserve)
                assert batch.switch == switch
                assert not switch or not batch.wait_only
        if phase < 2:
            observe(planner, plan(planner, path), 300 if path == PAIR else 7500)
            observe(planner, plan(planner, path, 2_350), 180)


def test_sticks_match_upstream_pulses_and_center_before_reopening():
    planner = DexPlanner()
    first = plan(planner, STICKS)
    assert first.mode == "sticks" and first.stick_ms == 2200
    assert first.count == 12 and first.expected == 90_050
    assert "双摇杆" in first.summary and "2200 ms" in first.summary
    assert "退回" not in observe(planner, first, 7500)
    assert plan(planner, STICKS).count == 53  # 800k guard binds
    second = plan(planner, STICKS, cap=2_000_000)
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
        assert "退回" in observe(planner, first, 1600 if failure == "slow" else 25_000)
    recovery = plan(planner, STICKS)
    assert recovery.mode == "national" and recovery.probe and recovery.count == 12
    assert recovery.stick_ms == 0 and run(recovery.text).count(("RIGHT", 4000)) == 12


def test_sparse_short_presses_are_not_controller_stalls_or_a_reason_to_enlarge_batches():
    planner = DexPlanner()
    old = '\n'.join(line for line in NATIONAL.read_text(encoding="utf-8").splitlines()
                    if not line.startswith("_神奥收尾"))
    for step, (requested, actual, script_s, position_s) in enumerate([
            (2050, 202, 19.09, 93.08), (1848, 170, 18.69, 60.8), (1678, 159, 18.39, 49.77)], 1):
        batch = planner.plan(NATIONAL, old, requested)
        assert batch.mode == "tap" and batch.tail_step == step and batch.upper >= 250
        assert ("L", 50) not in run(batch.text)
        planner.observe(batch, actual, script_s, correction_seconds=position_s)
    assert planner.plan(NATIONAL, old, 1519).wait_only
    planner.begin_target()
    assert planner.plan(NATIONAL, old, 1519).tail_step == 1


def test_sinnoh_can_be_disabled_and_timeouts_do_not_learn():
    planner = DexPlanner()
    marker = NATIONAL.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="神奥收尾"):
        planner.plan(NATIONAL, marker.replace("神奥收尾 = 1", "神奥收尾 = 7"), 2050)
    assert planner.plan(NATIONAL, marker.replace("神奥收尾 = 1", "神奥收尾 = 0"), 2050).mode == "tap"
    first = plan(planner, distance=2050)
    assert first.mode == "sinnoh" and first.count == 5
    planner.discard(first)
    fallback = plan(planner, distance=1750)
    assert fallback.mode == "tap" and fallback.tail_step == 2
    # No motion beyond natural time. Do not divide by zero or drop a rare frame.
    planner.observe(fallback, 78, 18, correction_seconds=61)
    planner.observe(plan(planner, distance=1672), 77, 18, correction_seconds=60)
    assert plan(planner, distance=1595).wait_only


def test_measured_national_68_holds_and_sparse_dex_learning():
    planner = DexPlanner()
    first = plan(planner)
    observe(planner, first, 3068)
    second = plan(planner)
    assert second.count == 64 and second.upper == 11_000
    observe(planner, second, 3068)
    # A previous pure National batch on console. Last tap in stock may
    # contribute a small extra gain, so allow estimation error.
    batch = plan(planner, distance=218_000)
    assert batch.count == 68
    msg = planner.observe(batch, 208637, 304.065, correction_seconds=99.2)
    assert "3066." in msg
    assert 3066 <= plan(planner).unit <= 3068
    # Do not call a 1,250 adv/s probe slow compared to this measured dex.
    stick = plan(planner, STICKS)
    assert "退回" not in observe(planner, stick, 3000)


def test_reserve_accounts_for_sparse_blinks_and_absolute_advances():
    from auto_bdsp_rng.rng_core import BDSPXorshift, SeedState32
    seed = SeedState32(17, 19, 23, 29)
    rng = BDSPXorshift(seed)
    hits = [i for i in range(15000) if rng.next() & 15 <= 1]
    start = max(range(8, len(hits)), key=lambda i: hits[i]-hits[i-8])
    trigger = hits[start] + 60
    floor = blink_reserve(seed, trigger)
    assert floor == trigger - hits[start-8] + 15 > 180
    result = plan(DexPlanner(), distance=2050, blink_floor=floor)
    assert result.reserve == floor and result.expected <= result.guard <= 2050-floor
    assert blink_reserve(None, 0) == 0


def test_cold_4961_and_small_zero_yield_replay():
    planner = DexPlanner()
    batch = plan(planner, distance=4961)
    assert batch.mode == "sinnoh_hold" and batch.count == 1
    assert [e for e in run(batch.text) if e[0] in {"RIGHT", "L"}] == [
        ("L", 50), ("RIGHT", 2000), ("RIGHT", 50), ("L", 50), ("RIGHT", 50)]
    planner.observe(batch, 2520, 24.4, correction_seconds=60)
    batch = plan(planner, distance=2441)
    assert batch.mode == "sinnoh" and batch.tail_step == 2
    assert "撤销" in planner.observe(batch, 230, 19, correction_seconds=50.9)
    assert plan(planner, distance=2211).mode == "tap"
    planner.begin_target()
    for remaining in (2050, 1950):
        batch = plan(planner, distance=remaining)
        assert batch.mode == "tap"
        assert "撤销" in planner.observe(batch, 100, 18, correction_seconds=50.9)
    assert plan(planner, distance=1850).wait_only
