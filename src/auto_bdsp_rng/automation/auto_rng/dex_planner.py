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

from auto_bdsp_rng.rng_core import BDSPXorshift, SeedPair64, SeedState32

from .scripts import DEFAULT_ADVANCE_SCRIPT_NAME

ADAPTIVE_NAME = "bdsp过帧_NS2自适应.txt"
FAST_NAME = "bdsp过帧_NS2双页.txt"
STICKS_NAME = "bdsp过帧_NS2双摇杆.txt"
_NAMES = {ADAPTIVE_NAME.casefold(): "national", FAST_NAME.casefold(): "pair", STICKS_NAME.casefold(): "sticks"}
_LABELS = {
    "national": "全国长按", "pair": "双页往返", "sticks": "双摇杆", "tap": "短按",
    "switch": "仅换位", "sinnoh_hold": "神奥长按", "sinnoh": "神奥短翻", "wait": "等待",
}
_TIMINGS = {"pair": ("_双页毫秒", 40, 100), "sticks": ("_双摇杆毫秒", 2000, 4000)}
# Signature of the non-comment statements in the v3.4.5 built-in script. Do not
# splice a different script or silently throw away arbitrary user customizations.
_STOCK = "91d841fab2efa946ba2775bf0135ff5cc9e48e33bb757a52da7401791111d46e"
# Estimate both script/menu work and its natural advances. Never subtract the
# upper safety allowance from a measurement. A sparse dex can gain only ~50
# advances without scrolling, including the 17 s of controller actions.
_OPEN = 50
_SINNOH = {"sinnoh", "sinnoh_hold"}
_SHORT = {"tap", *_SINNOH}
TAIL_DISTANCE = 5_000
TAIL_LIMIT = 3
_NATIONAL_FPS = 3068 / 4.27


def blink_reserve(seed: object, trigger: int) -> int:
    """Extra space for a sparse blink sequence. Never reduce the time-based floor.

    The base seed (NOT the already advanced timing_seed) indexes absolute
    advances. Keep eight full events before the final 60 advances, plus time
    to settle the camera. This is a guard, never a position measurement.
    """
    if isinstance(seed, SeedPair64):
        seed = seed.to_state32()
    if not isinstance(seed, SeedState32) or not any(seed.words) or trigger <= 0:
        return 0
    start = max(0, trigger - 512)
    rng = BDSPXorshift(seed)
    rng.jump(start)
    blinks = [i for i in range(start, trigger - 60) if (rng.next() & 15) <= 1]
    return trigger - blinks[-8] + 15 if len(blinks) >= 8 else trigger - start


def is_dex_script(path: Path | str | None) -> bool:
    return path is not None and Path(path).name.casefold() in _NAMES


def _statements(text: str) -> list[str]:
    return [cmd for line in text.splitlines() if (cmd := line.partition("#")[0].strip())]


def _check_template(text: str, kind: str) -> tuple[int, bool]:
    text = text.lstrip("\ufeff")
    code = _statements(text)
    # Old markers remain valid and never instruct an unrequested L toggle.
    sinnoh = False
    if len(code) >= 4 and code[-3].startswith("_神奥收尾"):
        key, _, value = code.pop(-3).partition("=")
        if key.strip() != "_神奥收尾" or value.strip() not in ("0", "1"):
            raise ValueError("神奥收尾须为 0 或 1")
        sinnoh = value.strip() == "1"
    timed = kind in _TIMINGS
    if (f"# NS2-DEX-1 {kind}" not in text.splitlines() or len(code) != 3 + timed
            or not code[0].startswith("_目标帧数 = ") or not code[0].partition("=")[-1].strip().isdecimal()
            or code[-2] != "$目标帧数 = _目标帧数 - 300" or not code[-1].startswith("PRINT ")):
        raise ValueError("NS2 过帧模板已改动，请恢复与文件名匹配的内置模板")
    if not timed:
        return 0, sinnoh
    name, low, high = _TIMINGS[kind]
    key, _, value = code[1].partition("=")
    if key.strip() != name or not value.strip().isdecimal() or not low <= int(value) <= high:
        raise ValueError(f"{name[1:]}须为 {low} 到 {high} 的整数")
    return int(value), sinnoh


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
    guard: int = 0
    unit: float = 0
    upper: float = 0
    tail_step: int = 0
    reason: str = ""
    refined: bool = False

    @property
    def coverage(self) -> int:
        # Do not shrink the unique-match window to the point estimate when
        # calibrating an unfamiliar dex, even if it is expected to be sparse.
        if self.mode not in _PROFILES:
            return self.guard
        return max(self.guard, self.count * _PROFILES[self.mode].high + 500)

    @property
    def checks(self) -> int:
        return 7 if self.expected <= 40_000 and self.coverage <= 95_000 else 12

    @property
    def wait_only(self) -> bool:
        return self.mode == "wait"

    @property
    def summary(self) -> str:
        cadence = f"（单向 {self.stick_ms} ms）" if self.mode == "pair" else ""
        if self.mode == "sticks":
            cadence = f"（右推 {self.stick_ms} ms）"
        counts = f" × {self.count:,}" if self.count else ""
        tail = f"尾段 {self.tail_step}/{TAIL_LIMIT} · " if self.tail_step else ""
        return (f"NS2 {tail}{'试翻' if self.probe else '分段'} · {_LABELS[self.mode]}{cadence}{counts}，"
                f"距触发 {self.requested:,}，单段上限 {self.cap:,}，本段预计推进 {self.expected:,}，"
                f"预计剩余 {self.requested - self.expected:,}，保护预算 {self.guard:,}，校正预留 {self.reserve:,}，"
                f"{'本段换位' if self.switch else '保持队首'}"
                + (f"，{self.reason}" if self.refined else ""))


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
    "national": _Profile(3068, 11000, 1200, 12000, 3, (12, 64, 600), 0.035),
    "sticks": _Profile(7500, 15000, 1200, 15000, 3, (12, 64, 600), 0.06),
    "pair": _Profile(300, 700, 60, 800, 60, (256, 1250, 20000), 0.10),
    # These are two different populations. Sparse National pages can add
    # almost nothing. Sinnoh short presses are an opt-in, unmeasured prior.
    "tap": _Profile(30, 250, 0, 460, 4, (40, 64, 100), 0.20),
    "sinnoh": _Profile(150, 250, 0, 460, 4, (20, 32, 40), 0.20),
    # Closely spaced targets may not have a calibrated National rate yet.
    "sinnoh_hold": _Profile(2340, 3200, 1100, 4000, 1, (2, 3, 3), 0.12),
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
        drift = self.samples > 0 and (self.gain <= 0 or abs(observed / self.gain - 1) > 0.15)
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
        # One low sample must not cause a huge second jump. In particular,
        # blank pages are not representative of the next block of pages.
        if self.samples < 2 or mode in _SHORT:
            self.upper = max(self.upper, _PROFILES[mode].upper)
        return drift


def _movements(plan: DexPlan) -> list[str]:
    if plan.mode == "sinnoh_hold":
        return ["L", "WAIT 2000", f"FOR {plan.count}", "RIGHT 2000", "WAIT 200", "NEXT",
                "RIGHT", "WAIT 1000", "L", "WAIT 2000"]
    if plan.mode in _SHORT:
        # Follow the stock short-scroll order. Repeatedly visiting the same
        # two unknown entries on a sparse dex can yield almost no advances.
        toggle = ["L", "WAIT 2000"] if plan.mode == "sinnoh" else []
        right = (plan.count + 1) // 2
        return [*toggle, *(["RIGHT", "WAIT 300"] * right),
                *(["LEFT", "WAIT 300"] * (plan.count - right)), *toggle]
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
    if plan.count:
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
        self.begin_target()
        self._correction_reserve = 180

    @property
    def tail_steps(self) -> int:
        return self._tail_steps

    def begin_target(self, *, tail_steps: int = 0) -> None:
        """Keep the run's measured rates but never carry the tail quota to a new target."""
        self._tail_steps = tail_steps
        self._poor_short = 0
        self._tail_slope: float | None = None

    def _refine_short(self, plan: DexPlan, floor: int) -> DexPlan:
        """Spend spare room on the *existing* second visit, never skip its position check.

        The full dex's L transitions add a significant fixed component. Dividing
        this by the sample count underestimates a shorter visit. Charge the full
        480 up front and also enforce a second, high-per-page envelope. This is
        an empirical option, not a guarantee. Never extrapolate to a lone tap.
        """
        slope, self._tail_slope = self._tail_slope, None
        if (slope is None or not 0 < floor <= 260 or plan.mode != "sinnoh"
                or plan.switch or plan.tail_step != 2 or self._stalls or self._poor_short
                or not 2 <= plan.count < 5 or plan.requested > 2_100):
            return plan
        room = min(plan.requested - plan.reserve, plan.cap)
        upper = max(190, ceil(slope * 1.30))
        for count in range(min(5, plan.count + 2), plan.count, -1):
            guard = max(480 + upper * count, 180 + 250 * count)
            if guard <= room:
                return replace(plan, count=count, expected=480 + round(slope * count),
                               guard=guard, unit=slope, upper=upper, probe=False, refined=True,
                               reason=f"同局实测短翻 {plan.count}→{count} 次，保留 7 眨校正")
        return plan

    def plan(
        self, path: Path | str, text: str, requested: int, *, switch: bool = False, cap: int = 800_000,
        blink_floor: int = 0, fast_tail: bool = False,
    ) -> DexPlan | None:
        if not is_dex_script(path):
            return None
        path = Path(path)
        kind = _NAMES[path.name.casefold()]
        stick_ms, sinnoh = _check_template(text, kind)
        stock = _stock(path)
        if requested <= 0 or cap < 1_000:
            raise ValueError("过帧距离必须为正，单段上限至少 1000 帧")
        if switch and requested < 180:
            raise ValueError("距触发不足 180 帧，来不及换位并校正")
        if stick_ms and stick_ms != self._timings.get(kind):
            self._rates[kind] = _Rate.initial(kind)
            self._timings[kind] = stick_ms
            self._disabled.discard(kind)
        if self._stalls >= 2 and requested > TAIL_DISTANCE:
            raise ValueError("连续两段图鉴推进异常，请检查 X 菜单、图鉴位置和手柄连接")
        reserve = max(self._correction_reserve, blink_floor) + 300 * int(switch)
        room = min(requested - reserve, cap)
        tail = requested <= TAIL_DISTANCE
        reason = ""
        if self._stalls >= 2:
            reason = "连续低收益，保护当前目标并等待"
        elif tail and self._tail_steps >= TAIL_LIMIT:
            reason = "已完成三段尾段操作，直接等待"
        elif self._poor_short >= 2 and room < self._rates["national"].upper + 280:
            reason = "连续两段短翻收益过低，直接等待"
        elif room < 280 + self._rates["tap"].upper:
            reason = "余量不足一次有保护的翻页，跳过空开图鉴"

        step = self._tail_steps + 1 if tail else 0
        if reason:
            # A required lead change is never lost when skipping the dex.
            plan = DexPlan("", "switch" if switch else "wait", 0, requested,
                           40 if switch else 0, min(reserve, requested - (40 if switch else 0)),
                           switch, False, cap=cap, guard=40 if switch else 0, tail_step=step if switch else 0,
                           reason=reason)
        else:
            mode = "tap"
            if kind in _TIMINGS and kind not in self._disabled and room - 280 >= max(12_000, self._rates[kind].upper):
                mode = kind
            elif room - 280 >= self._rates["national"].upper:
                mode = "national"
            elif sinnoh and "sinnoh" not in self._disabled:
                if room - 480 >= self._rates["sinnoh_hold"].upper:
                    mode = "sinnoh_hold"
                elif room - 480 >= self._rates["sinnoh"].upper:
                    mode = "sinnoh"
            fixed, overhead = (180, 480) if mode in _SINNOH else (_OPEN, 280)
            rate = self._rates[mode]
            limits = _PROFILES[mode].batch_limits
            count = min(int((room - overhead) // rate.upper), limits[min(2, rate.samples)])
            if count < 1:
                raise ValueError("图鉴预算不足，无法安排有效动作")
            expected = fixed + round(count * rate.gain)
            guard = overhead + ceil(count * rate.upper)
            plan = DexPlan("", mode, count, requested, expected, reserve, switch, rate.samples < 2,
                           stick_ms if mode in _TIMINGS else 0, cap, guard, rate.gain, rate.upper, step,
                           "按保护上界限次" if mode in _SHORT else "按实测分段" if rate.samples else "首批试翻")
        if plan.wait_only:
            return plan
        if fast_tail:
            plan = self._refine_short(plan, blink_floor)
        return replace(plan, text=_render(stock, plan))

    def discard(self, plan: DexPlan) -> None:
        """Abandon a batch with no trustworthy position. Never learn from a reset."""
        self._tail_slope = None
        self._tail_steps = max(self._tail_steps, plan.tail_step)
        if plan.mode in _SINNOH:
            self._disabled.update(_SINNOH)
        elif plan.mode in _TIMINGS:
            self._disabled.add(plan.mode)
        if plan.mode in _PROFILES:
            self._rates[plan.mode] = _Rate.initial(plan.mode)

    def observe(
        self, plan: DexPlan, actual: int, elapsed_seconds: float, *, correction_seconds: float = 0,
        first_check: bool = True,
    ) -> str:
        self._tail_slope = None
        if plan.tail_step:
            self._tail_steps = max(self._tail_steps, plan.tail_step)
        label = f"NS2 {_LABELS[plan.mode]} × {plan.count:,}，预计 {plan.expected:,}，校正差值 {actual:,}"
        if (not isfinite(actual) or actual <= 0 or not isfinite(elapsed_seconds) or elapsed_seconds <= 0
                or not isfinite(correction_seconds) or correction_seconds < 0):
            if plan.count and plan.mode not in _SHORT:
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
            return label
        profile = _PROFILES[plan.mode]
        gain = (net - (180 if plan.mode in _SINNOH else _OPEN)) / plan.count
        label += f"，估计每次 {gain:.1f} 帧"
        if plan.mode in _SHORT:
            # Low short-page yield is not evidence of a broken controller.
            extra = actual - (elapsed_seconds + correction_seconds) / 1.018
            poor = extra < 10 or gain <= 0
            self._poor_short = self._poor_short + 1 if poor else 0
            if poor or actual >= plan.requested or net > plan.guard:
                self.discard(plan)
                return label + "，短翻收益异常，保留目标并撤销本模式校准"
        else:
            self._stalls = self._stalls + 1 if gain < profile.low else 0
            self._poor_short = 0
        if actual >= plan.requested or not profile.low <= gain <= profile.high:
            self.discard(plan)
            if plan.mode in _TIMINGS:
                return label + f"，{_LABELS[plan.mode]}异常，退回全国长按"
            return label + "，超出预期，撤销本模式校准"
        # The short-return model has a different intercept. Never feed its
        # slope back into the long-run page model for the following round.
        if plan.refined:
            return label + f"，同局短翻净推进 {net} 帧，距触发还剩 {plan.requested - actual} 帧，不跨轮学习"
        if plan.count < profile.minimum_sample:
            return label + "，样本过短，保留原估计"
        rate = self._rates[plan.mode]
        drift = rate.update(gain, plan.mode)
        if (first_check and not drift and plan.mode == "sinnoh" and plan.tail_step == 1
                and not plan.switch and 8 <= plan.count <= 18 and 15 <= elapsed_seconds <= 40
                and 0 < correction_seconds <= 125 and not self._stalls):
            slope = (net - 480) / plan.count
            if 120 <= slope <= 165:
                self._tail_slope = slope
        if plan.mode in _TIMINGS:
            # Compare motion-only time; a short probe pays the whole menu and
            # swap cost once and would otherwise systematically lose.
            period_ms = 2 * plan.stick_ms if plan.mode == "pair" else plan.stick_ms + 200
            motion_time = max(plan.count * period_ms / 1000, elapsed_seconds - 16 - 13 * int(plan.switch))
            national = self._rates["national"]
            baseline = national.gain / 4.27 if national.samples >= 2 else _NATIONAL_FPS
            label += f"，全国长按参考 {baseline:.1f} 帧/秒"
            if drift or (net - _OPEN) / motion_time < baseline * 1.05:
                self.discard(plan)
                return label + f"，{_LABELS[plan.mode]}速度偏低或漂移，退回全国长按"
        return label + f"，{'偏差较大，重新试翻' if drift else '更新估计'}，下段按每次 {ceil(rate.upper)} 帧控制上限"
