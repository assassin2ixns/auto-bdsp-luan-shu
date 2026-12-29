"""Integration tests run without a console, serial board or camera."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from auto_bdsp_rng.automation.auto_rng.models import AutoRngConfig, AutoRngPhase, AutoRngSeedResult
from auto_bdsp_rng.automation.auto_rng.runner import AutoRngRunner, AutoRngServices
from auto_bdsp_rng.automation.auto_rng.ns2_trace import Ns2Trace
from auto_bdsp_rng.automation.auto_rng.dex_planner import ADAPTIVE_NAME
from auto_bdsp_rng.rng_core import BDSPXorshift, SeedState32

ROOT = Path(__file__).resolve().parents[1] / "script"
STATE = SeedState32(17, 19, 23, 29)


def make_runner(distance, script=ADAPTIVE_NAME, **overrides):
    events, inputs = [], []
    target = SimpleNamespace(advances=distance+156, ec=123, pid=456, height=255, shiny=1)
    cfg = AutoRngConfig(
        script_dir=ROOT, advance_script_path=ROOT/script, hit_script_path=ROOT/"玫瑰公园.txt",
        fixed_delay=96, start_phase=AutoRngPhase.CAPTURE_SEED, max_advances=6_000_000, **overrides,
    )
    service = AutoRngServices(
        allow_checked=True, trace=Ns2Trace("runner", lambda s: events.append(json.loads(s))),
        capture_seed=lambda: AutoRngSeedResult(STATE),
        search_candidates=lambda seed: [target], run_script_text=lambda s, path: inputs.append(s),
    )
    return AutoRngRunner(cfg, services=service), events, inputs


def test_automatic_probe_logs_measured_delta_and_preserves_target():
    runner, events, inputs = make_runner(4_200_145)
    def identify(seed):
        assert seed.checked_blinks == 12 and seed.expected_advances_hint < 100000
        return replace(seed, current_advances=88_765, measured_at=None, checked_blinks=0)
    runner.services = replace(runner.services, reidentify=identify)
    runner.run(max_steps=6)
    assert runner._locked_target.raw_target_advances == 4_200_301
    assert len(inputs) == 1 and "FOR 12" in inputs[0]
    plan = next(e for e in events if e["event"] == "segment.plan")
    result = next(e for e in events if e["event"] == "segment.result")
    assert plan["trigger"] == plan["requested"] == 4_200_145
    assert result["delta"] == 88_765 != result["predicted"]
    assert result["method"] == "checked12" and result["measured"]
    assert result["round"] == result["segment"] == 1


def test_ambiguous_position_forces_full_seed_and_forgets_old_target():
    runner, events, inputs = make_runner(4_200_145, "bdsp过帧.txt", verified_long=True)
    def identify(seed):
        assert seed.checked_blinks == 12
        raise ValueError("ambiguous")
    calls = []
    def full():
        calls.append(True)
        return AutoRngSeedResult(SeedState32(31, 37, 41, 43))
    runner.services = replace(runner.services, reidentify=identify, capture_full_seed=full,
                              measure_distance=lambda *args: None)
    progress = runner.run(max_steps=5)
    assert progress.phase == AutoRngPhase.SEARCH_TARGET and runner._locked_target is None
    assert len(inputs) == len(calls) == 1 and runner._checked == 0
    result = next(e for e in events if e["event"] == "segment.result")
    assert result["delta"] is None and not result["measured"]
    assert result["net_fps_est"] is None and result["method"] == "reseed"
    assert any(e["event"] == "position.fallback" for e in events)


def test_legacy_long_reseed_uses_exact_distance_without_reidentifying():
    runner, events, _ = make_runner(4_200_145, "bdsp过帧.txt")
    runner.services = replace(runner.services, measure_distance=lambda old, new, plan: 4_186_400,
                              capture_seed=iter([AutoRngSeedResult(STATE),
                                                 AutoRngSeedResult(SeedState32(31, 37, 41, 43))]).__next__)
    runner.run(max_steps=5)
    result = next(e for e in events if e["event"] == "segment.result")
    assert result["method"] == "reseed" and result["delta"] == 4_186_400
    assert result["error"] == -13_745


def test_tail_and_stop_do_not_issue_extra_inputs():
    runner, events, inputs = make_runner(355)
    assert runner.run(max_steps=4).phase == AutoRngPhase.FINAL_WAIT
    assert not inputs and events[-1]["event"] == "tail.wait"
    runner, events, inputs = make_runner(100_000)
    def identify(seed):
        runner.stop()
        raise RuntimeError("stopped")
    runner.services = replace(runner.services, reidentify=identify, capture_full_seed=lambda: pytest.fail("reseed"))
    runner.run()
    assert len(inputs) == 1 and events[-1]["stopped"]


def test_short_secondary_target_still_needs_party_switch():
    runner, events, inputs = make_runner(220, sync_mode=1, sync_nature="固执", has_body_filters=True)
    def search(seed, lead, nature):
        if nature is None:
            return []
        return [SimpleNamespace(advances=frame, ec=1, pid=2) for frame in (260, 376)]
    runner.services = replace(runner.services, search_sync=search)
    assert runner.run(max_steps=4).phase == AutoRngPhase.REIDENTIFY
    assert len(inputs) == 1 and "CALL 切换宝可梦" in inputs[0]
    event = next(e for e in events if e["event"] == "segment.plan")
    assert event["swap"] and event["mode"] == "switch" and event["requested"] == 220


@pytest.fixture
def window(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from auto_bdsp_rng.ui import main_window as ui
    from auto_bdsp_rng.blink_detection import BlinkCaptureConfig, ProjectXsTrackingConfig
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    from PySide6.QtCore import QSettings
    win = ui.MainWindow(profile_settings=QSettings(str(tmp_path / "player.ini"), QSettings.Format.IniFormat))
    win._set_profile_version(ui.GameVersion.SP)
    form = win.auto_rng_tab.target_form
    form.category_combo.setCurrentIndex(form.category_combo.findData("ramanasParkPureSpace"))
    win.auto_rng_tab.set_targets([(form.selected_record(), *form.current_filter())])
    def load(path, blink_count):
        return ProjectXsTrackingConfig(source_path=tmp_path/"config_regi.json", npc=0,
                    capture=BlinkCaptureConfig(tmp_path/"eye.png", (0,0,40,40), blink_count=blink_count))
    monkeypatch.setattr(ui, "load_project_xs_config", load)
    yield win
    win.close()
    app.processEvents()


def test_services_checked_observation_and_table_reuse(window, monkeypatch):
    from auto_bdsp_rng.ui import main_window as ui
    from auto_bdsp_rng.blink_detection import BlinkObservation
    config = make_runner(10_000, has_body_filters=True)[0].config
    services = window._build_auto_rng_services(config)
    assert services.allow_checked
    rng = BDSPXorshift(STATE)
    rng.jump(50_000)
    indices, kinds = [], []
    pos = 50_000
    while len(indices) < 12:
        value = rng.next() & 15
        if value <= 1:
            indices.append(pos)
            kinds.append(value)
        pos += 1
    def capture(cfg, **kwargs):
        assert cfg.blink_count == 12
        return BlinkObservation.from_sequences(kinds, [0]+[b-a for a, b in zip(indices, indices[1:])])
    monkeypatch.setattr(ui, "capture_player_blinks", capture)
    seed = AutoRngSeedResult(STATE, expected_advances_hint=50000, checked_blinks=12)
    result = services.reidentify(seed)
    assert result.current_advances == indices[-1] and result.seed == seed.seed and not result.checked_blinks
    calls = []
    monkeypatch.setattr(ui, "generate_static_candidates_multi",
                        lambda crit, *args, **kwargs: calls.append(crit.seed) or [])
    services.search_sync(seed, 255, None)
    services.search_sync(result, 255, None)
    services.search_sync(result, 3, 3)
    services.search_sync(replace(result, seed=SeedState32(1, 2, 3, 4)), 255, None)
    assert len(calls) == 3


def test_shadow_capture_and_forced_full_are_independent(window, monkeypatch):
    from auto_bdsp_rng.ui import main_window as ui
    config = make_runner(10_000, early_mode="shadow")[0].config
    services = window._build_auto_rng_services(config)
    options = []
    monkeypatch.setattr(ui, "capture_player_blinks", lambda cfg, **kwargs: options.append(kwargs))
    monkeypatch.setattr(window, "_recover_player_seed", lambda *args, **kwargs: SimpleNamespace(state=STATE))
    services.capture_seed()
    services.capture_full_seed()
    assert options[0]["early_mode"] == "shadow" and "early_mode" not in options[1]
    with pytest.raises(ValueError, match="逃跑"):
        window._build_auto_rng_services(replace(config, escape_continue=True))


@pytest.mark.parametrize("distance", [1, 5, 6, 29, 30, 59, 60, 61, 300, 400, 500])
def test_exact_fixed_flash_wait_is_not_deducted_twice(distance):
    runner, events, inputs = make_runner(distance)
    clock = [0.0]
    def sleep(seconds):
        clock[0] += seconds
    runner.services = replace(runner.services, monotonic=lambda: clock[0], sleep=sleep)
    runner.run(max_steps=9)
    hit, = [e for e in events if e["event"] == "hit.result"]
    assert hit["wait_remaining"] == hit["start_adv"] == hit["trigger"] == distance
    assert hit["wait_s"] == pytest.approx(distance * 1.018)
    assert hit["flash"] == 60 and hit["delay"] == 96 and hit["target"] == distance + 156
    assert len(inputs) == 1 and "_闪帧 = 60" in inputs[0]


@pytest.mark.parametrize("stop", [False, True])
def test_late_or_stopped_counter_never_submits_a_hit(stop):
    runner, events, inputs = make_runner(30)
    clock = [0.0]
    def sleep(seconds):
        clock[0] += seconds + 50
        if stop:
            runner.stop()
    runner.services = replace(runner.services, monotonic=lambda: clock[0], sleep=sleep)
    runner.run(max_steps=8)
    assert not inputs and not any(e["event"] == "hit.result" for e in events)
    assert stop or any(e["event"] == "target_missed" for e in events)


def test_unknown_ocr_retains_encounter_in_infinite_mode():
    from auto_bdsp_rng.automation.auto_rng.models import ShinyCheckResult
    runner, events, inputs = make_runner(60, loop_mode="infinite", shiny_threshold_seconds=4,
                                         auto_reverse=True, reverse_script_path=ROOT/"reverse.txt")
    clock = [0.0]
    def sleep(seconds):
        clock[0] += seconds
    runner.services = replace(runner.services, monotonic=lambda: clock[0], sleep=sleep,
                              run_hit_script_with_shiny_check=lambda *args: ShinyCheckResult(is_shiny=False))
    assert runner.run(max_steps=12).phase == AutoRngPhase.FAILED
    assert not inputs and sum(e["event"] == "hit.result" for e in events) == 1


@pytest.mark.parametrize("cap,hold", [(False, 3068), (True, 3068), (True, 7500)])
def test_long_plan_and_tail_with_virtual_clock(cap, hold):
    # Synthetic response curves. Does not treat the old script's requests
    # as observed advances or claim physical timings for Sinnoh taps.
    runner, events, inputs = make_runner(4_200_145, verified_long=cap)
    clock = [0.]
    def sleep(seconds):
        clock[0] += seconds
    def play(text, path):
        inputs.append(text)
        if path == ADAPTIVE_NAME:
            _, e = events[-2:]
            clock[0] += 17 + e["count"] * (4.27 if e["mode"] == "national" else .35)
    def identify(seed):
        e = next(e for e in reversed(events) if e["event"] == "segment.plan")
        assert seed.checked_blinks == e["checks"] and seed.checked_coverage == e["coverage"]
        assert e["guard"] + e["reserve"] <= e["requested"]
        assert e["count"] > 0
        dt = 101.8 if e["checks"] == 12 else 61.08
        clock[0] += dt
        n = e["count"]
        gain = {"national": 50+n*hold, "tap": 50+n*30, "sinnoh": 180+n*150, "sinnoh_hold": 180+n*2340}[e["mode"]]
        return AutoRngSeedResult(STATE, current_advances=seed.current_advances+gain+round(dt/1.018))
    runner.services = replace(runner.services, monotonic=lambda: clock[0], sleep=sleep,
                              run_script_text=play, reidentify=identify)
    runner.run(max_steps=120)
    hit, = [e for e in events if e["event"] == "hit.result"]
    assert hit["trigger"] == hit["start_adv"] == 4_200_145
    plans = [e for e in events if e["event"] == "segment.plan"]
    assert len(plans) <= (11 if cap else 15)
    assert sum(e["requested"] <= 5000 for e in plans) <= 3
    assert not any(e["event"] in ("target_missed", "position.fallback") for e in events)


@pytest.mark.parametrize("bad", [STATE, SeedState32(14, 13, 15, 16)])
def test_checked_inconsistent_or_stationary_result_forces_reseed(bad):
    runner, events, inputs = make_runner(2050)
    runner.services = replace(runner.services, capture_full_seed=lambda: AutoRngSeedResult(STATE),
                              reidentify=lambda s: AutoRngSeedResult(bad, current_advances=int(bad != STATE)))
    progress = runner.run(max_steps=5)
    assert progress.phase == AutoRngPhase.SEARCH_TARGET and len(inputs) == 1
    assert any(e["event"] == "position.fallback" for e in events)
    assert not runner._locked_target


def test_park_light_reaches_native_request_only_with_live_previews(window, tmp_path, monkeypatch):
    """Exercise UI preview matching rather than assuming the highlighted capture is raw."""
    import cv2
    import numpy as np
    from auto_bdsp_rng.automation.auto_rng import park_light as light
    from auto_bdsp_rng.ui import main_window as ui

    clock = [100.]
    original = light.ParkLight
    monkeypatch.setattr(light, "ParkLight", lambda **kw: original(clock=lambda: clock[0], **kw))
    config = make_runner(10_000)[0].config
    target = np.random.default_rng(45).integers(0, 250, (13, 13), dtype=np.uint8)
    (tmp_path / "eye.png").write_bytes(cv2.imencode(".png", target)[1].tobytes())
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    frame[4:17, 9:22] = target[:, :, None]
    packet = SimpleNamespace(frame=frame, sequence=1, timestamp_ns=0)
    client = SimpleNamespace(read_latest=lambda: packet)
    monkeypatch.setattr(window, "_new_broker_client", lambda: client)
    monkeypatch.setattr(window, "_video_source_connected", True)
    monkeypatch.setattr(window, "_active_auto_rng_run_id", "test")
    monkeypatch.setattr(window, "_restore_auto_preview_after_capture", lambda was_running: None)
    monkeypatch.setattr(window, "_recover_player_seed", lambda *args, **kwargs: SimpleNamespace(state=STATE))
    presses = []
    def send(*args, phase, allowed, **kwargs):
        assert allowed()
        presses.append(phase)
        return True
    monkeypatch.setattr(window.easycon_tab, "request_capture_keep_awake", send)
    def render(cfg):
        packet.timestamp_ns = round((clock[0] - .005) * 1e9)
        packet.sequence += 1
        source = window._synchronize_preview_source(cfg)
        payload = window._read_render_preview_frame((window._preview_generation, source, cfg, None, None))
        assert payload[4].match_score >= .99
        window._consume_preview_result((True, payload))
    used = []
    def capture(cfg, *, frame_callback, progress_callback, **kwargs):
        used.append(cfg)
        progress_callback(10, 40)
        for dt in (0, 59.75, .10, .16):
            clock[0] += dt
            frame_callback(frame)
            render(cfg)
        progress_callback(40, 40)
    monkeypatch.setattr(ui, "capture_player_blinks", capture)
    try:
        disabled = window._build_auto_rng_services(replace(config, park_keep_awake=False))
        assert disabled.wait_keep_awake is None
        disabled.capture_seed()
        assert not presses
        services = window._build_auto_rng_services(config)
        services.capture_seed()
        assert presses == ["seed"]
        for dt in (0, 59.75, .10, .16, 60):
            clock[0] += dt
            services.wait_keep_awake(19 if dt == 60 else 90)
            render(used[-1])
        assert presses == ["seed", "wait"]
    finally:
        window._close_preview_capture_on_worker()
