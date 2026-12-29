"""Local, single-use Ramanas Park checkpoint. Never restore a wall clock or replay inputs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time

from auto_bdsp_rng.resources import app_path
from auto_bdsp_rng.rng_core.seed import SeedPair64
from .models import AutoRngSeedResult


def resume_path() -> Path:
    return app_path("logs", "ns2-resume.json")


def task_key(config, profile, game, targets) -> str:
    # Lead order is mutable. Match the team type, nature, filters, save and scripts.
    scripts = [(p.name, sha256(p.read_bytes()).hexdigest()) for p in
               (config.hit_script_path, config.advance_script_path) if p is not None]
    data = [game, profile.tid, profile.sid, config.target_species, bool(config.sync_mode),
            config.sync_nature, config.fixed_flash_frames, scripts,
            [(str(r.category), str(sf), str(mode)) for r, sf, mode in targets]]
    return sha256(json.dumps(data, default=str, sort_keys=True).encode()).hexdigest()[:24]


@dataclass(frozen=True)
class Checkpoint:
    task: str
    run: str
    saved_at: int
    phase: str
    seed: str
    current: int
    expected: int
    coverage: int
    target: int
    pid: int
    ec: int
    delay: int
    sync: bool
    desired: bool
    tail_steps: int
    version: int = 1

    def validate(self):
        nums = (self.current, self.expected, self.coverage, self.target, self.pid, self.ec,
                self.delay, self.tail_steps, self.saved_at)
        if (self.version != 1 or self.phase not in {"tracking", "advancing", "switching", "hit"}
                or type(self.sync) is not bool or type(self.desired) is not bool
                or not all(type(v) is int and 0 <= v < 2**32 for v in nums)
                or not isinstance(self.seed, str) or not isinstance(self.task, str)
                or not isinstance(self.run, str) or self.tail_steps > 3
                or not any(SeedPair64.from_hex_words(self.seed.split()).seeds)):
            raise ValueError("断点字段无效")

    def origin(self) -> AutoRngSeedResult:
        self.validate()
        return AutoRngSeedResult(seed=SeedPair64.from_hex_words(self.seed.split()).to_state32(),
                                 seed_text=self.seed, current_advances=self.current)

    def matches(self, state, source):
        return (int(state.advances), int(state.pid), int(state.ec), source == "sync") == (
            self.target, self.pid, self.ec, self.desired)


@dataclass
class ResumeJournal:
    path: Path
    task: str

    def read(self) -> Checkpoint | None:
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            item = Checkpoint(**data)
            item.validate()
            return item
        except (TypeError, ValueError, OSError, AttributeError) as exc:
            raise ValueError("NS2 断点损坏或不可读，已阻止自动操作。请核实队首与进度并备份 logs/ns2-resume.json。") from exc

    def write(self, **values) -> None:
        item = Checkpoint(task=self.task, saved_at=int(time.time()), **values)
        item.validate()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                         prefix=".ns2-", delete=False)
        try:
            with tmp:
                json.dump(asdict(item), tmp, ensure_ascii=False)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, self.path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)


def capture_with_watchdog(capture, config, *, trace, should_stop, progress_callback,
                           clock=time.monotonic, **kwargs):
    """Poll even on identical frames. A stall must not impersonate a user stop."""
    last_progress = started = clock()
    count = 0
    deadline = max(300, config.blink_count * 22)

    def progress(done, total):
        nonlocal last_progress, count
        if done > count:
            last_progress, count = clock(), done
        progress_callback(done, total)

    def check():
        if should_stop():
            return True
        now = clock()
        if now - last_progress >= 120 or now - started >= deadline:
            trace.emit("capture.stalled", blinks=count, limit=config.blink_count,
                       idle_s=round(now-last_progress, 3), total_s=round(now-started, 3))
            raise TimeoutError("眨眼采集超时，请检查眼睛特写、画面和采集卡")
        return False

    return capture(config, should_stop=check, progress_callback=progress, **kwargs)
