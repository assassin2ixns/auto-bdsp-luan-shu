"""Log report tests use synthetic event payloads only."""
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from scripts import ns2_report as report


def _row(seq, event, *, run="secret-ID", turn=1, segment=1, **fields):
    data = dict(schema=1, event=event, seq=seq, run=run, round=turn, segment=segment, **fields)
    return "2026-01-02 00:00:01.111 [DEBUG] [NS2] " + json.dumps(data, ensure_ascii=False) + "\n"


def test_cross_day_windows_filename_cli_and_csv(tmp_path):
    folder = tmp_path / "跨日 日志"
    folder.mkdir()
    day = folder / "run_1.log"
    plan = _row(1, "segment.plan", predicted=4000, mode="pair", count=30, probe=True, swap=False, stick_ms=55)
    day.write_text(plan + _row(2, "segment.end", script_s=4), encoding="utf-8-sig")
    next_day = folder / "run_2.log"
    next_day.write_text(
        _row(3, "segment.result", method="checked12", measured=True, delta=3900, error=-100,
             net_fps_est=970, net_est=3880, before="secret-before", after="secret-after") +
        _row(4, "segment.plan", turn=2, segment=2, count=12) +
        _row(5, "segment.result", turn=2, segment=2, measured=False) +
        _row(1, "seed.result", run="secret-other", duration_s=230),
        encoding="utf-8",
    )
    output = tmp_path / "结果.csv"
    result = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", report.__file__, str(folder), str(day), "--csv", str(output)],
        check=True, capture_output=True, encoding="utf-8",
    )
    assert "共 2 次运行，3 轮，1 个实测段" in result.stdout
    assert "按脚本时长加权净速 970" in result.stdout
    assert "无可靠实测" in result.stdout and "重复 2" in result.stdout
    assert output.read_bytes().startswith(b"\xef\xbb\xbf")
    assert "secret-" not in output.read_text(encoding="utf-8-sig") + result.stdout
    with output.open(encoding="utf-8-sig", newline="") as stream:
        row, = csv.DictReader(stream)
    assert (row["mode"], row["count"], row["method"], row["error"]) == ("pair", "30", "checked12", "-100")
    assert row["script_s"] == "4" and row["swap"] == "0"


def test_malformed_conflicting_and_partial_logs(tmp_path, capsys):
    day = tmp_path / "run_test.log"
    day.write_text(
        "old log\n[DEBUG] [NS2] {\n[DEBUG] [NS2] []\n" +
        _row(1, "segment.plan", mode="national", count=20) +
        _row(2, "segment.result", measured=True, delta=10) +
        _row(2, "segment.result", measured=True, delta=20) +
        _row(3, "early.shadow", matched=True, saved_seconds=51) +
        _row(4, "early.shadow", matched=None) +
        _row(5, "early.shadow", matched=False, saved_seconds=300) +
        _row(6, "early.fallback") + _row(7, "position.fallback", reason="secret") +
        _row(8, "search.result", duration_s=0.4, reachable=1, limit=50000) +
        _row(9, "unknown") + _row(10, "early.used"), encoding="utf-8",
    )
    assert report.main([str(tmp_path / "*.log"), str(tmp_path / "missing")]) == 0
    text = capsys.readouterr().out
    for item in ("损坏行 2", "冲突 1", "缺定位结果", "影子验证一致 1/3", "不一致 1",
                 "预计节省均值 51", "定位回退 1", "可达 1", "0 个实测段"):
        assert item in text
    assert "secret" not in text


def test_untrusted_extra_fields_and_weighting(tmp_path):
    day = tmp_path / "run_summary.log"
    day.write_text(
        _row(1, "segment.result", mode="national", measured=True, delta=121, net_est=100,
             script_s=2, net_fps_est=50, method="=USER()") +
        _row(2, "segment.result", segment=2, mode="national", measured=True, delta=802,
             net_est=800, script_s=8, net_fps_est=100, count="=USER()") +
        _row(3, "segment.result", segment=3, mode="=USER()", measured=True, delta=42),
        encoding="utf-8",
    )
    events, _ = report.read_logs([day])
    lines, rows = report.summarize(events)
    assert len(rows) == 3 and "USER" not in repr((lines, rows))
    assert "按脚本时长加权净速 90" in lines[-1]


def test_empty_or_legacy_no_csv(tmp_path):
    output = tmp_path / "output.csv"
    assert report.main([str(tmp_path), "--csv", str(output)]) == 1
    assert not output.exists()


def test_real_run_log_and_trace_across_midnight(tmp_path):
    from auto_bdsp_rng.automation.auto_rng.models import AutoRngSeedResult
    from auto_bdsp_rng.automation.auto_rng.ns2_trace import Ns2Trace, Segment
    from auto_bdsp_rng.rng_core import SeedState32
    from auto_bdsp_rng.run_log import RunLogManager

    clock = datetime(2026, 1, 1, 23, 59, 55)
    log = RunLogManager(tmp_path, now=lambda: clock)
    log.enable()
    try:
        trace = Ns2Trace("secret-run", lambda message: log.write("NS2", message, level="DEBUG"))
        trace.round = 1
        trace.on_early(dict(event="early.verified", mode="shadow", reason="verified"))
        trace.on_early(dict(event="early.shadow", mode="shadow", matched=True, saved_seconds=52.2,
                            tail_consistent=False))
        trace.emit("seed.result", method="full", duration_s=300)
        trace.emit("search.result", duration_s=0.25, reachable=1, limit=123456)
        for i, (mode, method) in enumerate(zip(("switch", "open", "tap", "national"),
                                               ("checked7", "regular", "checked12", "reseed")), 1):
            trace.segment = i
            trace.emit("segment.plan", mode=mode, count=0 if i < 3 else 3, requested=5000,
                       predicted=200, swap=i == 1, probe=False, stick_ms=50)
            clock = datetime(2026, 1, 2, 0, 1, 1)
            trace.emit("segment.end", script_s=5.0)
            start = AutoRngSeedResult(SeedState32(1, 2, 3, 4), current_advances=10, measured_at=10)
            batch = Segment(start, 5000, 200, 5010, None, 10, 15)
            if i == 4:
                trace.emit("position.fallback", reason="no_unique_match")
            end = AutoRngSeedResult(SeedState32(5, 6, 7, 8), measured_at=75)
            trace.emit("segment.result", mode=mode, method=method, **batch.metrics(end, 230))
    finally:
        log.close()
    files = sorted(tmp_path.glob("run_*.log"))
    assert len(files) == 2
    events, stats = report.read_logs(files[::-1])
    assert not stats and len(events) == 17
    lines, rows = report.summarize(events)
    text = "\n".join(lines)
    for item in ("仅换位", "开关图鉴", "未唯一定位", "影子验证一致 1/1", "尾段异常 1", "合计 20 秒",
                 "段后定位合计 240 秒", "测种 1 次，均值 300 秒", "搜索 1 次，均值 0.25 秒"):
        assert item in text
    assert " × 0" not in text and "50 ms" not in text and "secret" not in text
    assert [row["mode"] for row in rows] == ["switch", "open", "tap", "national"]
    assert [row["method"] for row in rows] == ["checked7", "regular", "checked12", "reseed"]
    assert rows[0]["delta"] == 220 and rows[0]["error"] == 20 and rows[0]["to_trigger"] == 4780


def test_incomplete_round_marks_timing_coverage_and_run_order(tmp_path):
    path = tmp_path / "run_partial.log"
    path.write_text(
        _row(1, "segment.plan", run="z", mode="open") +
        _row(2, "segment.end", run="z", script_s=6) +
        _row(3, "segment.plan", run="z", segment=2, mode="switch") +
        _row(4, "position.fallback", run="z", reason="capture_failed") +
        _row(1, "early.skipped", run="a", reason="ineligible"), encoding="utf-8")
    events, _ = report.read_logs([path])
    lines, rows = report.summarize(events)
    text = "\n".join(lines)
    assert not rows
    assert text.index("采集失败") < text.index("跳过 1 次")
    assert "脚本合计 6 秒（1/2 段）" in text and "定位合计 —" in text


def test_sticks_errors_and_hit_duration(tmp_path):
    path = tmp_path / "run_round.log"
    path.write_text(
        _row(1, "round.start", t_ms=10) +
        _row(2, "segment.plan", mode="sticks", count=4) +
        _row(3, "segment.result", measured=True, method="checked12", delta=8811, script_s=16) +
        _row(4, "tail.wait", remaining=101) +
        _row(5, "hit.result", duration_s=42.2) +
        _row(6, "shiny.result", shiny=False) +
        _row(7, "segment.error", segment=2, script_s=5, error="secret-error") +
        _row(8, "seed.start", full=True) +
        _row(9, "position.observation", checked=12, capture_s=95.87) +
        _row(10, "position.unique", duration_s=0.02) +
        _row(11, "run.error", t_ms=123010, error="secret-run-error"), encoding="utf-8")
    events, _ = report.read_logs([path])
    lines, rows = report.summarize(events)
    text = "\n".join(lines)
    assert len(rows) == 1 and rows[0]["mode"] == "sticks" and "secret" not in text
    for item in ("最后记录 123 秒", "脚本合计 21 秒", "撞闪 1 次，均值 42.2 秒", "疑似闪光 0 次",
                 "直接等待 101 帧", "双摇杆 × 4", "脚本异常", "运行异常结束", "1 次测种缺结果记录",
                 "采集 1 次，均值 95.87 秒", "计算 1 次，均值 0.02 秒"):
        assert item in text


def test_tail_relocks_across_midnight_and_ignores_incoming_long_batch(tmp_path):
    start = tmp_path / "run_01.log"
    end = tmp_path / "run_02.log"
    start.write_text(
        _row(1, "target.lock", adv=11156, trigger=11000) +
        _row(2, "segment.plan", requested=11000, mode="national", count=2) +
        _row(3, "segment.result", method="checked7", measured=True, delta=6000, to_trigger=5000,
             script_s=22, position_s=55, net_est=5920) +
        _row(4, "segment.plan", segment=2, requested=5000, mode="sinnoh", count=2) +
        _row(5, "segment.end", segment=2, script_s=20), encoding="utf-8")
    end.write_text(
        _row(6, "position.result", segment=2, adv=9150) +
        _row(7, "segment.result", segment=2, method="checked7", measured=True,
             delta=3150, net_est=3080, to_trigger=1850, script_s=20, position_s=50) +
        _row(8, "search.result", segment=2, reachable=2) +
        _row(9, "target.lock", segment=2, adv=11156, trigger=11000) +
        _row(10, "segment.plan", segment=3, requested=1850, mode="tap", count=40) +
        _row(11, "segment.result", segment=3, method="checked7", measured=True, delta=1550,
             script_s=24.2, position_s=58, to_trigger=300) +
        _row(12, "hit.result", segment=3, trigger=11000, wait_remaining=297, wait_s=302.1),
        encoding="utf-8")
    events, _ = report.read_logs([end, start])
    lines, rows = report.summarize(events)
    tail, = [line for line in lines if "尾段 ≤" in line]
    assert "目标 11,156" in tail and "过帧 2 次，脚本 44.2 秒，段后定位 108 秒" in tail
    assert "等待 302.1 秒，末次余量 297 帧，越界 0/2 段" in tail
    assert any("神奥短翻" in line and "每次估计净推进 1,540 帧" in line for line in lines)
    assert any("短翻 × 40" in line and "每次估计净推进 —" in line for line in lines)
    assert rows[1]["mode"] == "sinnoh" and list(rows[1]) == list(report.COLUMNS)


def test_tail_never_merges_reseed_missed_target_missing_events_or_orphan_wait(tmp_path):
    path = tmp_path / "run_test.log"
    path.write_text(
        _row(1, "target.lock", adv=4600, trigger=4444) +
        _row(2, "segment.plan", requested=4444) +
        _row(3, "segment.end", script_s=16.3) +
        _row(4, "seed.result", duration_s=300) +
        _row(5, "segment.result", method="reseed", measured=False, position_s=300.1) +
        _row(6, "target.lock", segment=2, adv=4600, trigger=4444) +
        _row(7, "segment.result", segment=2, requested=4420, measured=True, delta=4425, to_trigger=-5) +
        _row(8, "target_missed", segment=2) +
        _row(9, "target.lock", segment=3, adv=5000, trigger=4844) +
        _row(10, "segment.plan", segment=3, requested=4844) +
        _row(11, "segment.end", segment=3, script_s=28) +
        _row(13, "hit.result", segment=3, wait_s=666) +
        _row(14, "target.lock", segment=4, adv=400, trigger=244) +
        _row(15, "tail.wait", segment=4, remaining=244) +
        _row(16, "hit.result", segment=4, wait_s=248.4) +
        _row(17, "target.lock", turn=2, adv=400, trigger=244) +
        _row(18, "hit.result", turn=2, wait_remaining=230, wait_s=234.1) +
        _row(19, "hit.result", turn=2, wait_remaining=400, wait_s=669), encoding="utf-8")
    events, _ = report.read_logs([path])
    lines, _ = report.summarize(events)
    a, b, c, d, e = [line for line in lines if "尾段 ≤" in line]
    assert "脚本 16.3 秒，段后定位 300.1 秒" in a and "末次余量 —" in a
    assert "末次余量 -5 帧，越界 1/1 段（错过目标）" in b
    assert "脚本 28 秒，段后定位 —，等待 —" in c and "日志有缺口" in c
    assert "过帧 0 次" in d and "等待 248.4 秒，末次余量 244 帧" in d
    assert "过帧 0 次" in e and "等待 234.1 秒，末次余量 230 帧" in e
