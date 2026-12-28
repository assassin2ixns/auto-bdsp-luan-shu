"""Offline NS2 segment report. Run: python scripts/ns2_report.py logs --csv segments.csv"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

MARKER = re.compile(r"\[DEBUG\]\s*\[NS2\]\s*")
EVENTS = {
    "target.lock", "position.result", "seed.failed", "reverse.error",
    "seed.script", "reverse.result", "round.start", "run.end", "run.error", "segment.plan", "segment.end", "segment.error", "segment.result",
    "seed.start", "seed.result", "search.result", "hit.result", "shiny.result", "target_missed", "cycle_no_candidate",
    "tail.wait", "distance.failed", "position.observation", "position.unique", "search.cache",
    "early.shadow", "early.used", "early.fallback", "early.skipped", "early.verified", "position.fallback",
}
TAIL = 5_000
MODES = {"national": "全国", "tap": "短翻", "pair": "双页", "wait": "等待",
         "stock": "原版", "legacy": "原版", "swap": "换位", "switch": "仅换位", "open": "开关图鉴",
         "sticks": "双摇杆", "sinnoh": "神奥短翻", "sinnoh_hold": "神奥长按"}
METHODS = {"reseed", "checked12", "checked7", "regular"}
SEED_METHODS = {"early", "fast", "manual", "regular", "full", "shadow", "reseed", "33", "40"}
REASONS = {
    "ambiguous": "多解", "no_match": "无匹配", "not_found": "无匹配",
    "no_unique_match": "未唯一定位", "capture_failed": "采集失败",
    "no_candidate": "无候选", "invalid_intervals": "间隔异常",
    "confirmation_failed": "验证失败", "mismatch": "结果不一致", "invalid_blinks": "眨眼异常",
}
COLUMNS = ("run_no", "round", "segment", "mode", "method", "probe", "swap", "stick_ms", "count",
           "requested", "predicted", "delta", "error", "to_trigger", "script_s", "position_s",
           "span_s", "net_est", "net_fps_est", "overall_fps")


def _number(value):
    if type(value) in (float, int) and -1e20 < value < 1e20 and math.isfinite(value):
        return value
    return None


def _fmt(value):
    if value is None:
        return "—"
    precision = 5 if 0 < abs(value) < 0.1 else 2
    return f"{value:,.{precision}f}".rstrip("0").rstrip(".")


def _average(events, key):
    values = [v for e in events if (v := _number(e.get(key))) is not None and v >= 0]
    return _fmt(mean(values)) if values else "—"


def _phase_time(segments, key):
    values = [r[key] for r in segments if r[key] is not None and r[key] >= 0]
    if not values:
        return "—"
    coverage = "" if len(values) == len(segments) else f"（{len(values)}/{len(segments)} 段）"
    return f"{_fmt(sum(values))} 秒{coverage}"


def _tail_lines(group):
    """Count only batches started in the tail. Do not prorate a long batch,
    extrapolate a wait from frames or join across a reseed or log gap.
    """
    lock = previous = remaining = planned = None
    tail = {}
    reseeded = False

    def describe(wait=None, note=""):
        if lock is None or not (tail or remaining is not None and 0 <= remaining <= TAIL):
            return []
        measured = [r["to_trigger"] for r in tail.values() if r["to_trigger"] is not None]
        overshot = sum(n < 0 for n in measured)
        coverage = f"{overshot}/{len(measured)} 段" if measured else "—"
        return [f"  目标 {_fmt(lock[0])} · 尾段 ≤{TAIL:,} 帧  过帧 {len(tail)} 次，"
                f"脚本 {_phase_time(tail.values(), 'script_s')}，段后定位 {_phase_time(tail.values(), 'position_s')}，"
                f"等待 {_fmt(wait)} 秒，末次余量 {_fmt(remaining)} 帧，越界 {coverage}{note}"]

    for event in group:
        name = event["event"]
        if lock is not None and event["seq"] != previous + 1:
            yield from describe(note="（日志有缺口，仅统计连续部分）")
            lock = None
        previous = event["seq"]
        trigger = _number(event.get("trigger"))
        if name == "target.lock":
            target = (_number(event.get("adv")), trigger)
            if not reseeded and None not in target and target == lock:
                continue
            yield from describe()
            lock, tail, remaining, reseeded, planned = target, {}, None, False, None
            continue
        if lock is None:
            continue
        if trigger is not None and lock[1] is not None and trigger != lock[1]:
            yield from describe(note="（触发点改变）")
            lock = None
        elif name in {"target_missed", "cycle_no_candidate", "round.start"}:
            yield from describe(note="（错过目标）" if name == "target_missed" else "")
            lock = None
        elif name == "seed.result":
            reseeded = True
        elif name in {"segment.plan", "segment.end", "segment.error", "segment.result"}:
            number = event["segment"]
            requested = _number(event.get("requested"))
            if name == "segment.plan":
                remaining = None
                planned = number if requested is not None and 0 < requested <= TAIL else None
                continue
            if name == "segment.result":
                reseeded |= event.get("method") == "reseed"
                remaining = _number(event.get("to_trigger")) if event.get("measured") is True else None
            if number != planned and (requested is None or not 0 < requested <= TAIL):
                continue
            row = tail.setdefault(number, dict(script_s=None, position_s=None, to_trigger=None))
            for key in ("script_s", "position_s"):
                if (value := _number(event.get(key))) is not None:
                    row[key] = value
            if name == "segment.result":
                row["to_trigger"] = remaining
        elif name == "tail.wait":
            remaining = _number(event.get("remaining"))
        elif name == "hit.result":
            if (frames := _number(event.get("wait_remaining"))) is not None:
                remaining = frames
            wait = _number(event.get("wait_s"))
            yield from describe(wait if wait is not None and wait >= 0 else None)
            lock = None
    yield from describe()


def read_logs(paths):
    """Merge copies and midnight rotations by the worker's own sequence."""
    seen = {}
    stats = Counter()
    for path in paths:
        try:
            with path.open(encoding="utf-8-sig", errors="replace") as stream:
                for line in stream:
                    marker = MARKER.search(line)
                    if marker is None:
                        continue
                    try:
                        event = json.loads(line[marker.end():])
                        if not isinstance(event, dict):
                            raise ValueError
                        if event.get("schema") != 1 or event.get("event") not in EVENTS:
                            continue
                        if not isinstance(event["run"], str) or not all(
                            type(event[k]) is int and 0 <= event[k] < 2**63 for k in ("seq", "round", "segment")
                        ):
                            raise ValueError
                        key = event["run"], event["seq"]
                    except (ValueError, KeyError, TypeError, RecursionError):
                        stats["bad"] += 1
                        continue
                    if key not in seen:
                        seen[key] = event
                    elif seen[key] == event:
                        stats["duplicate"] += 1
                    else:
                        # Reusing a sequence with different contents is unsafe.
                        seen[key] = None
                        stats["conflict"] += 1
        except OSError:
            stats["unreadable"] += 1
    # Preserve run order in the input, not the lexical order of random IDs.
    order = {}
    for run, _ in seen:
        order.setdefault(run, len(order))
    keys = sorted(seen, key=lambda key: (order[key[0]], key[1]))
    return [seen[key] for key in keys if seen[key] is not None], stats


def summarize(events):
    """Return printable lines and a strict, numeric/enum-only CSV projection."""
    lines, rows = [], []
    groups = defaultdict(list)
    run_numbers = {}
    for event in events:
        run = run_numbers.setdefault(event["run"], len(run_numbers) + 1)
        groups[run, event["round"]].append(event)
    for (run, turn), group in sorted(groups.items()):
        by_name, segments = defaultdict(list), defaultdict(dict)
        for event in group:
            name = event["event"]
            by_name[name].append(event)
            if name.startswith("segment."):
                segments[event["segment"]][name] = event
        seeds, searches = by_name["seed.result"], by_name["search.result"]
        lines.append(f"运行 {run} · 第 {turn} 轮  测种 {len(seeds)} 次，均值 {_average(seeds, 'duration_s')} 秒  "
                     f"搜索 {len(searches)} 次，均值 {_average(searches, 'duration_s')} 秒  "
                     f"定位回退 {len(by_name['position.fallback'])} 次")
        if by_name["round.start"]:
            start = _number(by_name["round.start"][0].get("t_ms"))
            finish = _number(group[-1].get("t_ms"))
            if start is not None and finish is not None and finish >= start:
                lines.append(f"  轮次开始至本轮最后记录 {_fmt((finish - start) / 1000)} 秒")
        if by_name["run.error"]:
            lines.append("  本次运行异常结束")
        elif by_name["run.end"] and by_name["run.end"][-1].get("stopped") is True:
            lines.append("  本次运行已停止")
        methods = Counter(str(e.get("method")) for e in seeds if str(e.get("method")) in SEED_METHODS)
        if methods:
            lines.append("  测种方式 " + "，".join(f"{k} × {n}" for k, n in methods.items()))
        missing_seeds = len(by_name["seed.start"]) - len(seeds)
        if missing_seeds > 0:
            lines.append(f"  另有 {missing_seeds} 次测种缺结果记录")
        reasons = Counter(REASONS.get(str(e.get("reason")), "其他")
                          for e in by_name["position.fallback"] + by_name["early.fallback"])
        if reasons:
            lines.append("  回退原因 " + "，".join(f"{k} × {n}" for k, n in reasons.items()))
        if searches:
            search = searches[-1]
            lines.append(f"  最后搜索上限 {_fmt(_number(search.get('limit')))} 帧，"
                         f"可达 {_fmt(_number(search.get('reachable')))} 个，搜索缓存命中 {len(by_name['search.cache'])} 次")
        if by_name["seed.script"]:
            lines.append(f"  测种前脚本均值 {_average(by_name['seed.script'], 'duration_s')} 秒")
        if by_name["reverse.result"]:
            lookups = by_name["reverse.result"]
            lines.append(f"  反查 {len(lookups)} 次，均值 {_average(lookups, 'duration_s')} 秒")
        if by_name["position.observation"]:
            obs, scans = by_name["position.observation"], by_name["position.unique"]
            lines.append(f"  定位眨眼采集 {len(obs)} 次，均值 {_average(obs, 'capture_s')} 秒。"
                         f"唯一匹配计算 {len(scans)} 次，均值 {_average(scans, 'duration_s')} 秒")
        if by_name["hit.result"]:
            hits = by_name["hit.result"]
            if any(e.get("wait_s") is not None for e in hits):
                lines.append(f"  撞闪前等待均值 {_average(hits, 'wait_s')} 秒")
            suspects = sum(e.get("shiny") is True for e in by_name["shiny.result"])
            lines.append(f"  撞闪 {len(hits)} 次，均值 {_average(hits, 'duration_s')} 秒，"
                         f"判闪记录 {len(by_name['shiny.result'])} 次，疑似闪光 {suspects} 次")
        if by_name["target_missed"] or by_name["cycle_no_candidate"]:
            lines.append(f"  错过目标 {len(by_name['target_missed'])} 次，无可达候选 {len(by_name['cycle_no_candidate'])} 次")
        if by_name["tail.wait"]:
            lines.append(f"  最后直接等待 {_fmt(_number(by_name['tail.wait'][-1].get('remaining')))} 帧")
        if by_name["distance.failed"]:
            lines.append(f"  重测种距离计算失败 {len(by_name['distance.failed'])} 次")
        shadow = by_name["early.shadow"]
        verified = [e for e in shadow if e.get("matched") is True]
        mismatches = sum(e.get("matched") is False for e in shadow)
        if any(name.startswith("early.") and items for name, items in by_name.items()):
            lines.append(f"  提前测种通过 {len(by_name['early.verified'])} 次，采用 {len(by_name['early.used'])} 次，"
                         f"回退 {len(by_name['early.fallback'])} 次，跳过 {len(by_name['early.skipped'])} 次")
        if shadow:
            tails = sum(e.get("tail_consistent") is False for e in shadow)
            lines.append(f"  影子验证一致 {len(verified)}/{len(shadow)}，不一致 {mismatches}，"
                         f"未判定 {len(shadow) - len(verified) - mismatches}，尾段异常 {tails}，"
                         f"一致样本预计节省均值 {_average(verified, 'saved_seconds')} 秒")
        segment_times = []
        for number, parts in sorted(segments.items()):
            result = parts.get("segment.result", {})
            merged = {**parts.get("segment.plan", {}), **parts.get("segment.end", {}),
                      **parts.get("segment.error", {}), **result}
            # Never emit raw run IDs, seed pairs, error strings or paths.
            mode = str(merged.get("mode", ""))
            method = str(result.get("method", ""))
            row = {key: _number(merged.get(key)) for key in COLUMNS}
            row.update(run_no=run, round=turn, segment=number, mode=mode if mode in MODES else "unknown",
                       method=method if method in METHODS else "unknown")
            for key in ("swap", "probe"):
                if type(merged.get(key)) is bool:
                    row[key] = int(merged[key])
            segment_times.append(row)
            prefix = f"  段 {number} {MODES.get(mode, '其他')}"
            if row["count"]:
                prefix += f" × {_fmt(row['count'])}"
            if row["probe"]:
                prefix += "（试翻）"
            if row["swap"] and mode not in {"switch", "swap"}:
                prefix += "（换位）"
            prefix += f"  脚本 {_fmt(row['script_s'])} 秒"
            if "segment.error" in parts or parts.get("segment.end", {}).get("stopped") is True:
                lines.append(prefix + ("  脚本异常" if "segment.error" in parts else "  脚本被中止"))
                continue
            if result.get("measured") is not True or (row["delta"] or 0) <= 0:
                lines.append(prefix + ("  无可靠实测" if result else "  缺定位结果"))
                continue
            rows.append(row)
            unit = ""
            if mode in {"national", "sticks", "pair", "tap", "sinnoh", "sinnoh_hold"} and (row["count"] or 0) >= 1:
                gain = row["net_est"] / row["count"] if row["net_est"] is not None else None
                unit = f"每次估计净推进 {_fmt(gain)} 帧（含菜单），"
            lines.append(prefix + f"  {row['method']}  预计 {_fmt(row['predicted'])} 帧，"
                         f"实测 {_fmt(row['delta'])} 帧，估算净速 {_fmt(row['net_fps_est'])} 帧/秒，"
                         f"{unit}距触发 {_fmt(row['to_trigger'])} 帧")
        if segment_times:
            lines.append(f"  本轮 {len(segment_times)} 段，过帧脚本合计 {_phase_time(segment_times, 'script_s')}，"
                         f"段后定位合计 {_phase_time(segment_times, 'position_s')}（可包含重测种）")
        lines.extend(_tail_lines(group))
    lines.append(f"共 {len(run_numbers)} 次运行，{len(groups)} 轮，{len(rows)} 个实测段。"
                 "实测推进含定位期间的自然推进，净速为扣除自然推进后的估计。")
    modes = defaultdict(list)
    for row in rows:
        if (row["script_s"] or 0) > 0 and (row["net_est"] or 0) > 0 and (row["net_fps_est"] or 0) > 0:
            stick = row["stick_ms"] if row["mode"] in {"pair", "sticks"} else None
            modes[row["mode"], stick, row["probe"]].append(row)
    for (mode, stick, probe), batch in modes.items():
        speed = sum(r["net_est"] for r in batch) / sum(r["script_s"] for r in batch)
        label = MODES.get(mode, "其他") + (f" {_fmt(stick)} ms" if stick else "")
        lines.append(f"{label}{'试翻' if probe else ''} {len(batch)} 段，按脚本时长加权净速 {_fmt(speed)} 帧/秒")
    return lines, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="读取本地 NS2 日志，按运行、轮次、过帧段汇总。")
    parser.add_argument("logs", nargs="+", help="日志文件、目录或通配符，可跨日")
    parser.add_argument("--csv", type=Path, help="导出实测段，UTF-8 CSV，不含 Seed")
    args = parser.parse_args(argv)
    paths = []
    missing = 0
    for arg in args.logs:
        path = Path(arg)
        found = (sorted(path.glob("run_*.log")) if path.is_dir() else
                 [path] if path.is_file() else sorted(map(Path, glob.glob(arg))))
        if not found:
            missing += 1
        paths.extend(found)
    events, stats = read_logs(paths)
    print(f"输入 {len(paths)} 个文件，缺失或不可读 {missing + stats['unreadable']}，"
          f"损坏行 {stats['bad']}，重复 {stats['duplicate']}，冲突 {stats['conflict']}。")
    if not events:
        print("未找到可分析的 NS2 诊断事件。请检查运行日志是否开启、文件是否为新版原始 .log。")
        return 1
    lines, rows = summarize(events)
    print(*lines, sep="\n")
    if args.csv:
        if args.csv.suffix.lower() != ".csv" or any(args.csv.resolve() == p.resolve() for p in paths):
            parser.error("输出需为单独的 .csv 文件")
        try:
            with args.csv.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
        except OSError:
            print("CSV 无法写入，请检查输出目录、权限和文件占用。", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
