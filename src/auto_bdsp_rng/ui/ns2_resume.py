"""Only offered on explicit Start. No input is sent until confirmation and a fresh position."""
import time
from dataclasses import replace
from PySide6.QtWidgets import QMessageBox
from auto_bdsp_rng.automation.auto_rng.models import AutoRngPhase


def choose_resume(parent, config, services):
    journal = services.journal
    item = journal.read() if journal else None
    if item is None:
        return services
    box = QMessageBox(parent)
    box.setWindowTitle("NS2 实验 3 · 上次任务")
    box.setIcon(QMessageBox.Icon.Warning)
    when = time.strftime("%m-%d %H:%M", time.localtime(item.saved_at))
    desc = f"{when}　目标 {item.target:,} 帧　PID {item.pid:08X}　delay {item.delay}"
    compatible = journal.task == item.task and config.max_advances >= item.target
    options = []
    if item.phase == "hit":
        box.setText("上次可能已进入战斗，请先检查是否闪光。不会重放撞闪脚本。")
    elif not compatible:
        box.setText("档案、筛选、脚本或搜索范围与断点不符。要续跑请取消并恢复原配置。")
    else:
        # Even a successful script has no hardware acknowledgement of the team order.
        pending = item.phase == "switching"
        assumed = "同步" if item.sync else "普通"
        box.setText(("换位时中断，队首未知。" if pending else f"上次脚本记录的队首为{assumed}。")
                    + "仅当游戏未重启且已回到放大的眼睛特写时，才可继续同一局。")
        for sync in ([item.sync, not item.sync] if config.sync_mode else [False]):
            label = "同步" if sync else "普通"
            btn = box.addButton(f"队首{label}，继续本局", QMessageBox.ButtonRole.AcceptRole)
            options.append((btn, sync))
    box.setInformativeText(desc + "\n续跑会先重新校正并核对原目标。已读档请放弃旧断点，按存档队首重新开始。")
    reset = None
    if config.start_phase == AutoRngPhase.RUN_SEED_SCRIPT:
        reset = box.addButton("放弃断点，重新读档测种", QMessageBox.ButtonRole.DestructiveRole)
    cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec()
    selected = box.clickedButton()
    if reset is not None and selected is reset:
        journal.clear()
        services.trace.emit("resume.discard", previous_run=item.run, phase=item.phase)
        return services
    for btn, active in options:
        if selected is btn:
            services.trace.emit("resume.confirm", previous_run=item.run, previous_phase=item.phase,
                                recorded=item.sync, confirmed=active, target=item.target)
            return replace(services, resume=replace(item, sync=active, phase="tracking"))
    return None
