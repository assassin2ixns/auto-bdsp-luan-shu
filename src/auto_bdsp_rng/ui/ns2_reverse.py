"""Guarded inspection of the summary pages after the user's capture macro.

Only pages identified on consecutive captures may trigger a RIGHT press. No
button can be sent after a stats page, and no further macro is run here.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from auto_bdsp_rng.automation.auto_rng import pokemon_info_ocr as ocr
from auto_bdsp_rng.automation.auto_rng.models import ReverseLookupResult
from auto_bdsp_rng.automation.auto_rng.ns2_trace import Ns2Trace
from auto_bdsp_rng.automation.auto_rng.ocr_regions import OcrRegionConfig, STAT_FIELD_NAMES
from auto_bdsp_rng.automation.auto_rng.runner import _NATURE_MAP
from auto_bdsp_rng.automation.auto_rng.search import generate_static_candidates
from auto_bdsp_rng.image_io import write_image

_NAMES = tuple(STAT_FIELD_NAMES.values())
# Numbers only, relative to the 16:9 BDSP Chinese summary view, not the preview widget.
_BOXES = (
    (.201, .157, .144, .058), (.373, .282, .084, .060), (.373, .453, .084, .058),
    (.086, .282, .084, .060), (.086, .453, .084, .058), (.230, .567, .084, .056),
)
_MAX_READS = 10
_PAGE_NAMES = {"stats": "能力页", "notes": "笔记页", "summary": "基本信息页", "unknown": "页面未确认"}


def _enhance(frame):
    """Lift a dimmed console image without pressing a game button."""
    white = float(np.percentile(frame[::12, ::12], 95))
    gain = min(5., 228. / white) if 20 <= white < 165 else 1.
    return (cv2.convertScaleAbs(frame, alpha=gain) if gain > 1 else frame), round(gain, 2)


def _classify(rows):
    words = [ocr._norm(str(row["text"])).upper() for row in rows
             if float(row.get("confidence") or 0) >= .55]
    text = " ".join(words)
    if sum(name in text for name in _NAMES) >= 3:
        return "stats"
    notes = sum(word in text for word in ("性格", "遇见", "相遇", "命中注定", "训练家笔记", "喜欢"))
    nature = any(name in text for name in _NATURE_MAP)
    phrase = bool(ocr._complete_characteristic_matches(ocr._full_frame_characteristic_texts(rows)))
    if notes >= 2 or (notes and (nature or phrase)) or (nature and phrase):
        return "notes"
    if (("经验" in text or "下一级" in text or "下1级" in text)
            and any(word in text for word in ("训练家", "主人", "IDNO", "属性", "图鉴编号"))):
        return "summary"
    return "unknown"


def _notes(image, rows, regions):
    names = {name for row in rows if float(row.get("confidence") or 0) >= .7
             for name in _NATURE_MAP if name in ocr._norm(str(row["text"]))}
    phrases = ocr._complete_characteristic_matches(ocr._full_frame_characteristic_texts(rows))
    if not names or not phrases:
        nature, phrase = ocr._extract_notes_from_regions(image, regions)
        if not names and nature in _NATURE_MAP:
            names.add(nature)
        if not phrases and phrase:
            phrases.update(ocr._complete_characteristic_matches([phrase]))
    return (next(iter(names)) if len(names) == 1 else None,
            next(iter(phrases)) if len(phrases) == 1 else None)


def _boxes(width, height):
    return OcrRegionConfig({
        field: (round(x*width), round(y*height), round(w*width), round(h*height))
        for field, (x, y, w, h) in zip(STAT_FIELD_NAMES, _BOXES)
    })


def _positioned_numbers(rows):
    """Recover unlabeled values only if they occupy the actual hexagon on this page."""
    boxes = _boxes(1280, 720)
    result = {}
    for field, name in STAT_FIELD_NAMES.items():
        box = boxes.get(field)
        hits = []
        for row in rows:
            x, y = ocr._row_center(row.get("bbox"))
            if (box.x <= x < box.x+box.width and box.y <= y < box.y+box.height
                    and float(row.get("confidence") or 0) >= .65):
                value = ocr._extract_stat_value_text(str(row["text"]), use_max_hp=field == "hp")
                if value is not None and 10 <= value <= 999:
                    hits.append(value)
        if len(set(hits)) == 1:
            result[name] = hits[0]
    return result


def _read_stats(image, rows, regions, level, observation):
    """Require a complete reading from one image. Never carry digits across frames."""
    broad = ocr._extract_stats(rows)
    observation["panel"] = broad
    readings = {"panel": broad}
    if regions.has_all_stats():
        try:
            readings["custom"] = ocr._extract_stats_from_regions(image, regions, expansion_level=level)
        except Exception as exc:
            observation["custom_error"] = str(exc)
    if not any(v and len(v) == 6 and min(v.values()) >= 10 for v in readings.values()) or level:
        # Use the same frame at another scale. A missing stat never comes from
        # another screenshot or a candidate's predicted value.
        scaled = cv2.resize(image, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        boxes = _boxes(1920, 1080)
        positioned = observation["positioned"].copy()
        if len(positioned) >= 4:
            for field, name in STAT_FIELD_NAMES.items():
                if name in positioned:
                    continue
                box = boxes.get(field)
                expanded = ocr._expanded_stat_region(box, 1920, 1080, level)
                found = ocr._extract_region_number(ocr._ocr_rows_for_region(scaled, expanded),
                                                   field=field, anchor_region=box)
                if found is not None:
                    positioned[name] = found
            readings["local"] = positioned
        if len(positioned) < 6 or level >= 2:
            try:
                readings["relative"] = ocr._extract_stats_from_regions(scaled, boxes, expansion_level=level)
            except Exception as exc:
                observation["relative_error"] = str(exc)
    observation["readings"] = readings
    # Different full readings stay separate until checked against the actual seed.
    return {tuple(int(v[name]) for name in _NAMES)
            for v in readings.values() if v and set(v) == set(_NAMES)
            and all(10 <= int(value) <= 999 for value in v.values())}


def matching_states(criteria, records, compute_stat, cancellation, values, nature, characteristic):
    """Compare six actual stats, using each predicted nature if notes are unavailable."""
    candidates = []
    for record in records:
        bases = record.species_info.stats
        for state in generate_static_candidates(replace(criteria, record=record), cancellation=cancellation):
            if nature is not None and state.nature != _NATURE_MAP[nature]:
                continue
            if not all(compute_stat(bases[i], state.ivs[i], state.level, state.nature, i) == values[i]
                       for i in range(6)):
                continue
            if characteristic and ocr.compute_characteristic(state.ec, list(state.ivs)) != characteristic:
                continue
            object.__setattr__(state, "_reverse_species", record.description)
            candidates.append(state)
    return candidates


@dataclass
class ReverseReader:
    regions: OcrRegionConfig
    trace: Ns2Trace
    directory: Path
    log: Callable[[str], None]
    check: Callable[[], None]
    capture: Callable[[], np.ndarray]
    turn: Callable[[], None]
    frames: dict[str, np.ndarray] = field(default_factory=dict, init=False)
    observations: list[dict] = field(default_factory=list, init=False)

    def _diagnostics(self, reason, context):
        """The last original frame per page is kept locally only on an unsafe result."""
        try:
            path = Path(self.directory) / "ns2-reverse" / (
                datetime.now().strftime("%Y%m%d-%H%M%S-%f") + f"-r{self.trace.round}")
            path.mkdir(parents=True, exist_ok=False)
            data = dict(reason=reason, run=self.trace.run_id, round=self.trace.round,
                        regions=self.regions.to_settings_dict(), observations=self.observations, **context)
            (path/"diagnostic.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            for page, image in self.frames.items():
                write_image(path/f"{page}.png", image)
            self.trace.emit("reverse.diagnostic", reason=reason, directory=str(path))
            self.log(f"[自动反查] {reason}。诊断保存在 {path}")
        except Exception as exc:
            self.log(f"[自动反查] {reason}。诊断保存失败：{exc}")

    def inspect(self, search, *, target, delay, context):
        self.frames.clear()
        self.observations.clear()
        try:
            return self._inspect(search, target, delay, context)
        except Exception as exc:
            self.check()  # A user stop must propagate, never restart or press a button.
            self._diagnostics(f"反查异常 {exc}", context)
            raise
        finally:
            self.frames.clear()

    def _inspect(self, search, target, delay, context):
        turns = stats_reads = 0
        last_page = None
        prior = set()
        searched = {}
        confirmed = {}
        last_note = (None, None)
        nature = characteristic = None
        details = {}
        settle = 1.
        reason = "未稳定识别完整六项能力值"
        for attempt in range(1, _MAX_READS+1):
            self.check()
            time.sleep(settle)
            settle = .45
            self.check()
            info = {"attempt": attempt, "page": "unknown", "turns": turns}
            self.observations.append(info)
            values = set()
            page = "unknown"
            frame = self.capture()
            self.check()
            try:
                image, info["gain"] = _enhance(frame)
                panel = cv2.resize(image, (1280, 720))
                rows = ocr._ocr_rows(panel, (.006, .533, .095, .900))
                page = _classify(rows)
                info["positioned"] = _positioned_numbers(rows)
                if len(info["positioned"]) >= 4:
                    page = "stats"
                info["page"] = page
                if page == "stats":
                    stats_reads += 1
                    values = _read_stats(image, rows, self.regions, min(2, stats_reads-1), info)
                elif page == "notes" and not stats_reads:
                    info["notes"] = _notes(image, rows, self.regions)
            except Exception as exc:
                info["error"] = str(exc)
                info["page"] = page = "unknown"
            self.check()
            if isinstance(frame, np.ndarray) and frame.size:
                self.frames[page] = frame.copy()
            self.trace.emit("reverse.page", **info)
            message = f"[自动反查] 第 {attempt} 次检查，{_PAGE_NAMES[page]}，已翻页 {turns} 次"
            if page == "stats":
                message += f"，局部读数 {info.get('positioned', {})}，完整六项 {sorted(values)}"
            elif "notes" in info:
                message += f"，性格和个性 {info['notes']}"
            self.log(message + (f"，异常 {info['error']}" if "error" in info else ""))
            if page == "stats":
                for reading in sorted(values & prior):
                    if reading not in searched:
                        searched[reading] = search(reading, nature, characteristic)
                confirmed = {v: searched[v] for v in values & prior if searched[v]}
                if confirmed:
                    break
                if stats_reads >= 5:
                    break
            elif (not stats_reads and page in ("notes", "summary") and page == last_page
                  and attempt <= _MAX_READS - (4 if page == "summary" else 2)):
                if turns >= 2 or (page == "summary" and turns):
                    reason = "已达到安全翻页上限"
                    break
                if page == "notes":
                    nature, characteristic = [
                        a if a == b else None for a, b in zip(last_note, info["notes"])
                    ]
                self.trace.emit("reverse.right", page=page, number=turns+1)
                self.check()
                self.turn()
                turns += 1
                settle = 1.6
                page = None
            last_page, prior = page, values
            last_note = info.get("notes", (None, None))

        complete = bool(searched)
        chosen = next(iter(confirmed)) if len(confirmed) == 1 else None
        candidates = confirmed[chosen] if chosen else []
        details.update(nature=nature, characteristic=characteristic,
                       characteristic_match_failed=characteristic is None)
        if chosen or len(searched) == 1:
            details["stats"] = dict(zip(_NAMES, chosen or next(iter(searched))))
        delays = [int(state.advances) - target + delay for state in candidates]
        self.check()
        if not candidates or len(set(delays)) > 1 or any(s.shiny for s in candidates):
            if len(confirmed) > 1:
                reason = "多组六项读数都能匹配，拒绝自动采样"
            elif candidates:
                reason = "反查有多个 delay 或包含疑似异色"
            elif complete:
                reason = "六项已确认，范围内未匹配"
            self._diagnostics(reason, {**context, "stats": details, "delays": delays})
        for state, actual in zip(candidates, delays):
            self.log(f"[自动反查] {state._reverse_species} advances={state.advances} "
                     f"delay={actual} PID={state.pid:08X} IV={state.ivs} 异色={state.shiny}")
        result = ReverseLookupResult(candidates=tuple(candidates), delays=tuple(sorted(set(delays))),
                                     stats_recognized=complete, search_performed=complete,
                                     attempts=len(self.observations))
        return result, (candidates, characteristic, delays or None, details)
