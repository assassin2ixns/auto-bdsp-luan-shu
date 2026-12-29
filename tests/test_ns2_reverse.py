from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from auto_bdsp_rng.automation.auto_rng.models import AutoRngSeedResult, AutoRngTarget
from auto_bdsp_rng.automation.auto_rng.ns2_trace import Ns2Trace
from auto_bdsp_rng.automation.auto_rng.ocr_regions import OcrRegionConfig
from auto_bdsp_rng.gen8_static import Profile8
from auto_bdsp_rng.rng_core import SeedPair64
from auto_bdsp_rng.rng_core.cancellation import SearchCancelled
from auto_bdsp_rng.ui import ns2_reverse as reverse
from tests.test_ns2_workflow import ROOT, make_runner, window


def rows(*texts):
    return [dict(text=text, confidence=.99) for text in texts]


NOTES = rows("固执的性格", "在玫瑰公园相遇", "经常睡午觉")
SUMMARY = rows("经验值", "属性", "ID No.")
STATS = rows("HP 73/213", "攻击170", "防御306", "特攻86", "特防164", "速度78")
VALUES = (213, 170, 306, 86, 164, 78)
FAKE = SimpleNamespace(advances=999, shiny=0, _reverse_species="Regirock", pid=1, ivs=(0,)*6)


@pytest.fixture
def reader(monkeypatch, tmp_path):
    monkeypatch.setattr(reverse.time, "sleep", lambda *_: None)
    monkeypatch.setattr(reverse.ocr, "_extract_stats_from_regions", lambda *a, **kw: None)
    events, buttons = [], []
    reader = reverse.ReverseReader(
        regions=OcrRegionConfig(), trace=Ns2Trace("test", lambda s: events.append(json.loads(s))),
        directory=tmp_path, log=lambda _: None, check=lambda: None,
        capture=lambda: np.full((180, 320, 3), 58, np.uint8),
        turn=lambda: buttons.append("RIGHT"),
    )
    return reader, events, buttons


def run(reader, monkeypatch, pages, search=lambda *_: [FAKE]):
    fake = iter(pages)
    monkeypatch.setattr(reverse.ocr, "_ocr_rows", lambda *_: next(fake, []))
    return reader.inspect(search, target=1000, delay=96, context={})


@pytest.mark.parametrize("prefix,count", [
    ([], 0), ([NOTES], 0), ([SUMMARY]*2+[NOTES]*2, 2),
    ([NOTES]*2, 1), ([NOTES]*4, 2),
])
def test_no_blind_right_and_no_replay(reader, monkeypatch, prefix, count):
    capture, events, presses = reader
    result, history = run(capture, monkeypatch, prefix+[STATS]*2)
    assert result.stats_recognized and result.search_performed and result.delays == (95,)
    assert tuple(history[3]["stats"].values()) == VALUES
    assert len(presses) == count
    assert events[-1]["gain"] > 3
    if count:
        assert history[1] == "经常睡午觉" and history[3]["nature"] == "固执"


@pytest.mark.parametrize("pages,count", [
    ([rows("战斗", "去吧")] * 10, 0),
    ([NOTES]*10, 2),
    ([STATS[:-1], STATS[1:]]*4, 0),
    ([STATS]*1+[NOTES]*9, 0),
    ([STATS, rows(*["HP 210/210", "攻击100", "防御100", "特防100", "特攻95", "速度86"])]*4, 0),
])
def test_incomplete_and_unstable_are_never_used(reader, monkeypatch, tmp_path, pages, count):
    capture, _, presses = reader
    result, history = run(capture, monkeypatch, pages, lambda *_: pytest.fail("should not search"))
    assert not result.stats_recognized and not result.search_performed
    assert not result.delays and history[2] is None and len(presses) == count
    directory, = (tmp_path / "ns2-reverse").iterdir()
    assert list(directory.glob("*.png"))
    assert json.loads((directory / "diagnostic.json").read_text("utf-8"))["observations"]


def test_no_match_is_different_from_no_stats(reader, monkeypatch):
    capture, _, presses = reader
    seen = []
    result, _ = run(capture, monkeypatch, [STATS]*6, lambda *v: seen.append(v) or [])
    assert result.stats_recognized and result.search_performed and not result.delays
    assert not presses and seen == [(VALUES, None, None)]


def test_bad_config_recovers_on_relative_boxes(reader, monkeypatch):
    capture, _, presses = reader
    from auto_bdsp_rng.automation.auto_rng.ocr_regions import STAT_REGION_FIELDS
    capture.regions = OcrRegionConfig({k: (0, 0, 1, 1) for k in STAT_REGION_FIELDS})
    def numbers(image, regions, **kwargs):
        if regions is not capture.regions:
            assert image.shape[:2] == (1080, 1920)
            return dict(zip(reverse._NAMES, VALUES))
    monkeypatch.setattr(reverse.ocr, "_extract_stats_from_regions", numbers)
    result, _ = run(capture, monkeypatch, [STATS[:-1]]*2)
    assert result.delays == (95,) and not presses


def test_cancel_before_turn_stops(reader, monkeypatch):
    capture, _, presses = reader
    def check():
        if len(capture.observations) == 2:
            raise SearchCancelled("stop")
    capture.check = check
    with pytest.raises(SearchCancelled):
        run(capture, monkeypatch, [NOTES]*2)
    assert not presses


@pytest.mark.parametrize("notes", [True, False])
def test_synthetic_regirock_seed_offline(window, monkeypatch, tmp_path, notes):
    """Use the real matcher on a level-70 case, with mocked OCR rows and hardware."""
    from auto_bdsp_rng.data import get_static_encounters
    record = next(r for r in get_static_encounters() if r.description == "Regirock")
    _, sf, mode = window.auto_rng_tab.targets()[0]
    window.auto_rng_tab.set_targets([(record, sf, mode)])
    config = make_runner(10_000, auto_reverse=True, target_species=377,
                         reverse_script_path=ROOT / "玫瑰公园捕捉反查脚本.txt")[0].config
    pressed = []
    backend = SimpleNamespace(run_script_text=lambda *a, **kw: pressed.append("macro"))
    monkeypatch.setattr(window, "_current_profile", lambda: Profile8(version="SP", tid=1, sid=2))
    monkeypatch.setattr(window, "_prepare_auto_easycon_script", lambda name: backend)
    monkeypatch.setattr(window, "_finalize_auto_script_result", lambda *args: None)
    monkeypatch.setattr(window, "_send_easycon_right", lambda *a, **kw: pressed.append("RIGHT"))
    monkeypatch.setattr(window, "_capture_preview_frame_for_config",
                        lambda *_: np.full((180, 320, 3), 200, np.uint8))
    monkeypatch.setattr(window._run_log_manager, "_directory", tmp_path)
    monkeypatch.setattr(reverse.time, "sleep", lambda *_: None)
    monkeypatch.setattr(reverse.ocr, "_extract_stats_from_regions", lambda *a, **kw: None)
    pages = iter(([NOTES]*2 if notes else []) + [STATS]*2)
    monkeypatch.setattr(reverse.ocr, "_ocr_rows", lambda *args: next(pages, []))
    services = window._build_auto_rng_services(config)
    seed = SeedPair64.from_hex_words("1111111122222222 3333333344444444".split())
    target = AutoRngTarget(8820, sync_source="sync", sync_nature=3, used_delay=96)
    outcome = services.run_reverse_lookup(AutoRngSeedResult(seed), target)
    if not notes:
        assert pressed == ["macro"]
        assert outcome.delays == (95, 96)
        assert [state.shiny for state in outcome.candidates] == [0, 1]
        return
    assert pressed == ["macro", "RIGHT"]
    assert outcome.delays == (96,)
    state, = outcome.candidates
    assert state.shiny and state.advances == target.raw_target_advances
    assert state._reverse_species == "Regirock"


def test_five_unlabeled_numbers_one_local_reread(reader, monkeypatch):
    capture, _, presses = reader
    positioned = []
    for (x, y, w, h), v in zip(reverse._BOXES, VALUES[:-1]):
        cx, cy = 1280*(x+w/2), 720*(y+h/2)
        positioned.append(dict(text=str(v), confidence=.99,
                               bbox=[[cx-4,cy-3], [cx+4,cy-3], [cx+4,cy+3], [cx-4,cy+3]]))
    probes = []
    def missing_speed(image, box):
        probes.append(box)
        assert box.y > 560 and image.shape[:2] == (1080, 1920)
        return rows("78")
    monkeypatch.setattr(reverse.ocr, "_ocr_rows_for_region", missing_speed)
    result, history = run(capture, monkeypatch, [positioned]*2)
    assert result.delays == (95,) and not presses and len(probes) == 2
    assert tuple(history[3]["stats"].values()) == VALUES
