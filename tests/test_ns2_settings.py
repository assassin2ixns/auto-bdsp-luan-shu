"""Exercise the settings transaction through the actual Qt dialog."""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication

from auto_bdsp_rng.automation.auto_rng.dex_planner import ADAPTIVE_NAME, FAST_NAME, STICKS_NAME
from auto_bdsp_rng.automation.auto_rng.scripts import DEFAULT_ADVANCE_SCRIPT_NAME
from auto_bdsp_rng.ui.auto_rng_panel import AutoRngPanel


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def settings(path):
    return QSettings(str(path / "settings.ini"), QSettings.Format.IniFormat)


def verify(panel, expected):
    config = panel.build_config()
    assert panel.strategy_dialog.lab_values() == expected
    assert (config.early_mode, config.verified_long) == expected


def test_ns2_default_and_cancel_preserve_legacy_settings(app, tmp_path):
    saved = settings(tmp_path)
    saved.setValue("reseed_threshold_frames", 100_000)
    for name in (DEFAULT_ADVANCE_SCRIPT_NAME, ADAPTIVE_NAME, FAST_NAME, STICKS_NAME):
        (tmp_path / name).write_text("_目标帧数 = 1000\n", encoding="utf-8")
    panel = AutoRngPanel(script_dir=tmp_path, settings=saved)
    verify(panel, ("off", False))
    assert panel.build_config().advance_script_path == tmp_path / DEFAULT_ADVANCE_SCRIPT_NAME
    dialog = panel.strategy_dialog

    def edit_then_cancel():
        dialog.park_fast_tail.setChecked(False)
        dialog.set_lab_values("fast", True)
        dialog.reseed_threshold_frames.setValue(200_000)
        dialog.cancel_button.click()

    QTimer.singleShot(0, edit_then_cancel)
    panel.strategy_settings_button.click()
    verify(panel, ("off", False))
    assert panel.build_config().park_fast_tail
    assert panel.build_config().reseed_threshold_frames == 100_000
    assert not saved.contains("ns2_early_mode")
    assert not saved.contains("ns2_verified_long")


@pytest.mark.parametrize("mode, checked", [("shadow", False), ("fast", True), ("off", True)])
def test_ns2_commit_reopen_and_restore_are_transactional(app, tmp_path, mode, checked):
    saved = settings(tmp_path)
    panel = AutoRngPanel(script_dir=tmp_path, settings=saved)
    dialog = panel.strategy_dialog
    before = panel.build_config()

    def accept():
        dialog.early_mode.setCurrentIndex(dialog.early_mode.findData(mode))
        dialog.verified_long.setChecked(checked)
        dialog.park_fast_tail.setChecked(False)
        dialog.reseed_threshold_frames.setValue(123_456)
        dialog.ok_button.click()

    QTimer.singleShot(0, accept)
    panel.strategy_settings_button.click()
    verify(panel, (mode, checked))
    assert (before.early_mode, before.verified_long) == ("off", False)
    saved.sync()
    restored_settings = settings(tmp_path)
    restored = AutoRngPanel(script_dir=tmp_path, settings=restored_settings)
    verify(restored, (mode, checked))
    assert not restored.build_config().park_fast_tail
    assert restored.build_config().reseed_threshold_frames == 123_456
    reopened = restored.strategy_dialog

    def reset_and_close():
        reopened.restore_defaults_button.click()
        reopened.close()

    QTimer.singleShot(0, reset_and_close)
    restored.strategy_settings_button.click()
    verify(restored, (mode, checked))
    assert restored.build_config().reseed_threshold_frames == 123_456
    assert restored_settings.value("ns2_early_mode") == mode
    assert restored_settings.value("ns2_verified_long", type=bool) is checked

    def reset_and_accept():
        reopened.restore_defaults_button.click()
        reopened.ok_button.click()

    QTimer.singleShot(0, reset_and_accept)
    restored.strategy_settings_button.click()
    verify(restored, ("off", False))
    restored.save_task_button.click()
    restored_settings.sync()
    reopened_panel = AutoRngPanel(script_dir=tmp_path, settings=settings(tmp_path))
    verify(reopened_panel, ("off", False))
    assert reopened_panel.build_config().reseed_threshold_frames == 900_000


@pytest.mark.parametrize("value, enabled", [("false", False), ("on?", False), ("1", True), ("TRUE", True)])
def test_ns2_unknown_mode_does_not_enable_early_capture(app, tmp_path, value, enabled):
    saved = settings(tmp_path)
    saved.setValue("ns2_early_mode", "unsupported")
    saved.setValue("ns2_verified_long", value)
    panel = AutoRngPanel(script_dir=tmp_path, settings=saved)
    verify(panel, ("off", enabled))


def test_park_keep_awake_disabled_and_cancelled_stays_off(app, tmp_path):
    saved = settings(tmp_path)
    panel = AutoRngPanel(script_dir=tmp_path, settings=saved)
    assert panel.build_config().park_keep_awake
    dialog = panel.strategy_dialog

    def disable():
        dialog.park_keep_awake.setChecked(False)
        dialog.ok_button.click()

    QTimer.singleShot(0, disable)
    panel.strategy_settings_button.click()
    assert not panel.build_config().park_keep_awake

    def restore_and_cancel():
        dialog.restore_defaults_button.click()
        dialog.cancel_button.click()

    QTimer.singleShot(0, restore_and_cancel)
    panel.strategy_settings_button.click()
    assert not panel.build_config().park_keep_awake
    restored = AutoRngPanel(script_dir=tmp_path, settings=settings(tmp_path))
    assert not restored.build_config().park_keep_awake
