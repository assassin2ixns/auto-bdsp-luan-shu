"""Opt-in, per-run Ramanas Park planning. Counts are input commands, not RNG advances.

The registration scripts are inert on their own. The runner supplies an observation
only after a successful same-seed reidentification. Each batch uses exactly one kind of
movement, so its gain can be estimated without fitting several unknowns at once.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from math import ceil, isfinite
from pathlib import Path

from .scripts import DEFAULT_ADVANCE_SCRIPT_NAME

ADAPTIVE_NAME = "bdsp过帧_NS2自适应.txt"
FAST_NAME = "bdsp过帧_NS2双页.txt"
STICKS_NAME = "bdsp过帧_NS2双摇杆.txt"
_NAMES = {ADAPTIVE_NAME.casefold(): "national", FAST_NAME.casefold(): "pair", STICKS_NAME.casefold(): "sticks"}
_LABELS = {
    "national": "全国长按", "pair": "双页往返", "sticks": "双摇杆", "tap": "短按",
    "switch": "仅换位", "open": "开关图鉴", "wait": "等待",
}
_TIMINGS = {"pair": ("_双页毫秒", 40, 100), "sticks": ("_双摇杆毫秒", 2000, 4000)}
# Signature of the non-comment statements in the v3.4.5 built-in script. Do not
# splice a different script or silently throw away arbitrary user customizations.
_STOCK = "91d841fab2efa946ba2775bf0135ff5cc9e48e33bb757a52da7401791111d46e"
_OPEN = 180  # approximate fixed cost of opening the dex, used for estimates only


def is_dex_script(path: Path | str | None) -> bool:
    return path is not None and Path(path).name.casefold() in _NAMES


def _statements(text: str) -> list[str]:
    return [cmd for line in text.splitlines() if (cmd := line.partition("#")[0].strip())]


def _check_template(text: str, kind: str) -> int:
    text = text.lstrip("\ufeff")
    code = _statements(text)
    timed = kind in _TIMINGS
    if (f"# NS2-DEX-1 {kind}" not in text.splitlines() or len(code) != 3 + timed
            or not code[0].startswith("_目标帧数 = ") or not code[0].partition("=")[-1].strip().isdecimal()
            or code[-2] != "$目标帧数 = _目标帧数 - 300" or not code[-1].startswith("PRINT ")):
        raise ValueError("NS2 过帧模板已改动，请恢复与文件名匹配的内置模板")
    if not timed:
        return 0
    name, low, high = _TIMINGS[kind]
    key, _, value = code[1].partition("=")
    if key.strip() != name or not value.strip().isdecimal() or not low <= int(value) <= high:
        raise ValueError(f"{name[1:]}须为 {low} 到 {high} 的整数")
    return int(value)


def _stock(path: Path) -> list[str]:
    base = path.with_name(DEFAULT_ADVANCE_SCRIPT_NAME)
    try:
        code = _statements(base.read_text(encoding="utf-8-sig"))
        rod = code.index("PLUS UP") + 2
        direction = code[rod]
        if direction in {"UP", "DOWN", "LEFT", "RIGHT"}:
            code[rod] = "RIGHT"
        if sha256("\n".join(code).encode()).hexdigest() == _STOCK:
            code[rod] = direction
            return code
    except (OSError, ValueError, IndexError):
        pass
    raise ValueError(f"需要同目录 v3.4.5 原版 {base.name}，只支持更改鱼竿方向或注释")


@dataclass(frozen=True)
class DexPlan:
    text: str
    mode: str
    count: int
    requested: int
    expected: int
    reserve: int
    switch: bool
    probe: bool
    stick_ms: int = 0
    cap: int = 800_000

    @property
    def wait_only(self) -> bool:
        return self.mode == "wait"

    @property
    def summary(self) -> str:
        cadence = f"（单向 {self.stick_ms} ms）" if self.mode == "pair" else ""
        if self.mode == "sticks":
            cadence = f"（右推 {self.stick_ms} ms）"
        counts = f" × {self.count:,}" if self.count else ""
        return (f"NS2 {'试翻' if self.probe else '分段'} · {_LABELS[self.mode]}{cadence}{counts}，"
                f"距触发 {self.requested:,}，单段上限 {self.cap:,}，本段预计推进 {self.expected:,}，"
                f"预计剩余 {self.requested - self.expected:,}，预留 {self.reserve:,}，"
                f"{'本段换位' if self.switch else '保持队首'}")


@dataclass(frozen=True)
class _Profile:
    gain: float
    upper: float
    low: int
    high: int
    minimum_sample: int
    batch_limits: tuple[int, int, int]
    margin: float


# These are planning priors, not certified rates. Even large requests start
# with a short probe, and observations outside the gain range are never learned.
_PROFILES = {
    "national": _Profile(7500, 11000, 1200, 12000, 3, (12, 64, 600), 0.04),
    "sticks": _Profile(7500, 15000, 1200, 15000, 3, (12, 64, 600), 0.06),
    "pair": _Profile(300, 700, 60, 800, 60, (256, 1250, 20000), 0.10),
    "tap": _Profile(180, 250, 45, 460, 5, (40, 64, 100), 0.20),
}


@dataclass
class _Rate:
    gain: float
    upper: float
    samples: int = 0

    @classmethod
    def initial(cls, mode: str) -> _Rate:
        profile = _PROFILES[mode]
        return cls(profile.gain, profile.upper)

    def update(self, observed: float, mode: str) -> bool:
        # Expand only after two comparable batches. Use the higher recent
        # observation for the guard, not just the smoothed gain.
        drift = self.samples > 0 and abs(observed / self.gain - 1) > 0.15
        old = self.gain
        if not self.samples or drift:
            self.gain = observed
            self.upper = max(self.upper if drift else 0, observed * 1.25)
            self.samples = 1
        else:
            self.gain = 0.6 * observed + 0.4 * old
            margin = _PROFILES[mode].margin
            self.upper = max(observed, old) * (1 + max(margin, 2 * abs(observed / old - 1)))
            self.samples += 1
        return drift


def _movements(plan: DexPlan) -> list[str]:
    if plan.mode == "tap":
        return [s for i in range(plan.count) for s in ("RIGHT" if i % 2 == 0 else "LEFT", "WAIT 300")]
    reopen = ["B", "WAIT 5000", "A", "WAIT 1000"]
    if plan.mode == "sticks":
        # v3.4.5 bdsp过帧(优化）.txt: keep both sticks pressed while pulsing
        # DOWN. Center both before any menu action and after the last cycle.
        block = 50
        move = ["RS RIGHT", "LS RIGHT", f"WAIT {plan.stick_ms}", "DOWN", "WAIT 150"]
        settle = ["RS RESET", "LS RESET"]
        reopen = ["LS DOWN,200", "WAIT 200", "B 200", "WAIT 1000", "A 500"]
    elif plan.mode == "pair":
        # Keep each period under three minutes even with some USB overhead.
        block = 75_000 // plan.stick_ms
        move = ["LS RIGHT", f"WAIT {plan.stick_ms}", "LS LEFT", f"WAIT {plan.stick_ms}"]
        settle = ["LS RESET", "WAIT 300"]
    else:
        block = 100
        move = ["RIGHT 4000", "WAIT 200"]
        settle = []
    # No reset on the final block. Each new block starts with neutral controls.
    lines: list[str] = []
    for start in range(0, plan.count, block):
        if start:
            lines.extend(reopen)
        lines.extend([f"FOR {min(block, plan.count - start)}", *move, "NEXT", *settle])
    return lines


def _render(stock: list[str], plan: DexPlan) -> str:
    # Only splice known boundaries in the verified template. Keep the original
    # zoom and rod steps, including the user's shortcut direction, and swap once.
    start = stock.index("WAIT 1000")
    open_dex = stock.index("X", start)
    close_dex = stock.index("ENDIF", stock.index("FOR $左翻页次数")) + 1
    rod = stock.index("IF $地下过帧 == 1", close_dex)
    lines = [
        f"_目标帧数 = {plan.expected}", f"$精灵切换开关 = {int(plan.switch)}", "$地下过帧 = 0",
        f"PRINT NS2{_LABELS[plan.mode]} & {plan.count} & 次", *stock[start:open_dex],
    ]
    if plan.count or plan.mode == "open":
        lines.extend(stock[open_dex:open_dex + 4])
        lines.extend(_movements(plan))
        if plan.mode == "sticks":
            # Match the longer post-scroll cooldown of the upstream variant.
            lines.extend(["WAIT 2000", "B", "WAIT 2000", "B", "WAIT 1000"])
        else:
            lines.extend(stock[close_dex:rod])
    lines.extend(stock[rod:])
    return "\n".join(lines) + "\n"


class DexPlanner:
    """Single-run calibration, intentionally never shared between consoles or processes."""

    def __init__(self) -> None:
        self._rates = {mode: _Rate.initial(mode) for mode in _PROFILES}
        self._timings: dict[str, int] = {}
        self._disabled: set[str] = set()
        self._stalls = 0
        self._open_disabled = False
        self._correction_reserve = 180

    def plan(
        self, path: Path | str, text: str, requested: int, *, switch: bool = False, cap: int = 800_000
    ) -> DexPlan | None:
        if not is_dex_script(path):
            return None
        path = Path(path)
        kind = _NAMES[path.name.casefold()]
        stick_ms = _check_template(text, kind)
        stock = _stock(path)
        if requested <= 0 or cap < 1_000:
            raise ValueError("过帧距离必须为正，单段上限至少 1000 帧")
        if switch and requested < 180:
            raise ValueError("距触发不足 180 帧，来不及换位并校正")
        if stick_ms and stick_ms != self._timings.get(kind):
            self._rates[kind] = _Rate.initial(kind)
            self._timings[kind] = stick_ms
            self._disabled.discard(kind)
        if self._stalls >= 2:
            raise ValueError("连续两段图鉴推进异常，请检查 X 菜单、图鉴位置和手柄连接")
        # Keep a floor for reidentification; slow blink captures widen the buffer.
        # An empty open/close helps avoid waiting through a whole last page.
        reserve = self._correction_reserve + 300 * int(switch)
        budget = min(requested - reserve, cap) - 280
        mode = "switch" if switch else "wait"
        count, expected, probe = 0, 40 if switch else 0, False
        if budget >= 0 and not self._open_disabled:
            mode, expected = "open", _OPEN
        if budget >= self._rates["tap"].upper:
            mode = "tap"
            if kind in _TIMINGS and kind not in self._disabled and budget >= max(12_000, self._rates[kind].upper):
                mode = kind
            elif budget >= self._rates["national"].upper:
                mode = "national"
            rate = self._rates[mode]
            # Do not let an uncalibrated nominal rate produce a multi-million
            # jump. The first two batch sizes intentionally differ.
            limits = _PROFILES[mode].batch_limits
            probe = rate.samples < 2
            count = min(int(budget // rate.upper), limits[min(2, rate.samples)])
            expected = _OPEN + round(count * rate.gain)
        reserve = min(reserve, requested - expected)
        plan = DexPlan("", mode, count, requested, expected, reserve, switch, probe,
                       stick_ms if mode in _TIMINGS else 0, cap)
        if plan.wait_only:
            return plan
        return replace(plan, text=_render(stock, plan))

    def discard(self, plan: DexPlan) -> None:
        """Abandon a batch with no trustworthy position. Never learn from a reset."""
        if plan.mode in _TIMINGS:
            self._disabled.add(plan.mode)
        if plan.mode in _PROFILES:
            self._rates[plan.mode] = _Rate.initial(plan.mode)

    def observe(
        self, plan: DexPlan, actual: int, elapsed_seconds: float, *, correction_seconds: float = 0
    ) -> str:
        label = f"NS2 {_LABELS[plan.mode]} × {plan.count:,}，预计 {plan.expected:,}，校正差值 {actual:,}"
        if (not isfinite(actual) or actual <= 0 or not isfinite(elapsed_seconds) or elapsed_seconds <= 0
                or not isfinite(correction_seconds) or correction_seconds < 0):
            if plan.count:
                self._stalls += 1
            self.discard(plan)
            return f"{label}，观测无效，已撤销本模式校准"
        # In the quiet room, the interval spent reidentifying consumes ~1 advance
        # per 1.018 seconds. Never count that interval as dex throughput.
        net = actual - round(correction_seconds / 1.018)
        label += f"，脚本 {elapsed_seconds:.2f} 秒，估计 {max(0, net) / elapsed_seconds:,.1f} 帧/秒"
        # A single slow correction can be a retry. Ease back toward the usual
        # buffer gradually, rather than penalize all later small moves forever.
        self._correction_reserve = min(450, max(180, self._correction_reserve - 40,
                                                 ceil(correction_seconds / 1.018) + 50))
        if not plan.count:
            if plan.mode == "open" and not 60 <= net <= 280:
                self._open_disabled = True
                return label + "，开关图鉴收益不稳，尾段改为等待"
            return label
        gain = (net - _OPEN) / plan.count
        profile = _PROFILES[plan.mode]
        label += f"，估计每次 {gain:.1f} 帧"
        self._stalls = self._stalls + 1 if gain < profile.low else 0
        if actual >= plan.requested or not profile.low <= gain <= profile.high:
            self.discard(plan)
            if plan.mode in _TIMINGS:
                return label + f"，{_LABELS[plan.mode]}异常，退回全国长按"
            return label + "，超出预期，撤销本模式校准"
        if plan.count < profile.minimum_sample:
            return label + "，样本过短，保留原估计"
        rate = self._rates[plan.mode]
        drift = rate.update(gain, plan.mode)
        if plan.mode in _TIMINGS:
            # Compare motion-only time; a short probe pays the whole menu and
            # swap cost once and would otherwise systematically lose.
            period_ms = 2 * plan.stick_ms if plan.mode == "pair" else plan.stick_ms + 200
            motion_time = max(plan.count * period_ms / 1000, elapsed_seconds - 16 - 13 * int(plan.switch))
            if drift or (net - _OPEN) / motion_time < 1500:
                self.discard(plan)
                return label + f"，{_LABELS[plan.mode]}速度偏低或漂移，退回全国长按"
        return label + f"，{'偏差较大，重新试翻' if drift else '更新估计'}，下段按每次 {ceil(rate.upper)} 帧控制上限"
