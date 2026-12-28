"""Exercise test-package isolation without invoking PyInstaller or installing tools."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from zipfile import ZipFile

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def builder(tmp_path):
    spec = importlib.util.spec_from_file_location("builder", REPO / "scripts/build_exe.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = tmp_path
    module.PROJECT_XS_ROOT = tmp_path / "third_party/Project_Xs_CHN"
    module.PROJECT_XS_OVERRIDES = tmp_path / "packaging/project_xs_overrides"
    module.PRIVATE_SPONSOR_ASSETS = tmp_path / "private_assets/sponsor"
    module.BUILD_DIR = tmp_path / "build"
    module.DIST_DIR = tmp_path / "dist" / module.APP_NAME
    module.RELEASE_DIR = tmp_path / "release"
    module.ZIP_PATH = module.RELEASE_DIR / module.ZIP_NAME
    return module


def _write(path, content=b"ok"):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(content)


def _mock_tools(monkeypatch, builder):
    calls = []

    def run(args, **kw):
        calls.append(args)
        if "PyInstaller" in args:
            out = Path(args[args.index("--distpath") + 1])
            if args[-1] == str(builder.SPEC_PATH):
                _write(out / builder.APP_NAME / f"{builder.EXE_NAME}.exe")
                _write(out / builder.APP_NAME / "_internal/private_assets/sponsor/alipay.jpg")
            elif "--onefile" in args:
                _write(out / "ns2_report.exe")
            else:
                _write(out / builder.UPDATER_EXE_NAME)

    monkeypatch.setattr(builder, "run", run)
    monkeypatch.setattr(builder, "ensure_venv", lambda host: host)
    for name in (
        "require_windows", "check_python_version", "remove_stale_native_extensions",
        "install_dependencies", "build_icon", "verify_packaged_ocr", "verify_packaged_easycon_ocr",
        "verify_packaged_unicode_paths",
    ):
        monkeypatch.setattr(builder, name, lambda *_: None)
    return calls


def test_ns2_build_and_clean_isolated_from_official(monkeypatch, builder, tmp_path):
    calls = _mock_tools(monkeypatch, builder)
    _write(tmp_path / "third_party/PokeFinder/Core/Resources/Personal/Gen8/personal_bdsp.bin")
    _write(builder.PROJECT_XS_ROOT / "src/rngtool.py")
    _write(builder.PROJECT_XS_ROOT / "src/windowcapture.py")
    _write(builder.PROJECT_XS_ROOT / "configs/test.json", b"{}")
    _write(tmp_path / "scripts/ns2_report.py")
    for script in ("bdsp过帧_NS2双页.txt", "bdsp过帧_NS2自适应.txt", "bdsp过帧_NS2双摇杆.txt"):
        _write(tmp_path / "script" / script)
    _write(builder.ZIP_PATH, b"official")
    _write(builder.DIST_DIR / "official.exe")
    assert builder.main(["--ns2"]) == 0
    assert not any(args[0] == "git" for args in calls)
    freezes = [args for args in calls if "PyInstaller" in args]
    assert len(freezes) == 3
    assert all(str(tmp_path / "build/ns2") in args for args in freezes[:2])
    assert str(tmp_path / "build/ns2/report") in freezes[2]
    assert [str(tmp_path / "dist/ns2/auto-bdsp-rng/ns2_report.exe"), "--help"] in calls
    zip_path = tmp_path / "release" / f"auto-bdsp-rng-ns2-{builder.VERSION}-lab2-windows-x64.zip"
    with ZipFile(zip_path) as archive:
        files = archive.namelist()
        assert all(name.startswith("auto-bdsp-rng-ns2/") and "private_assets" not in name for name in files)
        assert "auto-bdsp-rng-ns2/script/bdsp过帧_NS2自适应.txt" in files
        assert "auto-bdsp-rng-ns2/script/bdsp过帧_NS2双摇杆.txt" in files
        assert "auto-bdsp-rng-ns2/auto-bdsp-rng-updater.exe" in files
        assert "auto-bdsp-rng-ns2/ns2_report.exe" in files
        assert b"ns2_report.exe" in archive.read("auto-bdsp-rng-ns2/NS2-report.cmd")
        assert "auto-bdsp-rng-ns2/scripts/ns2_report.py" in files
        assert "NS2" in archive.read("auto-bdsp-rng-ns2/README.txt").decode()
    assert builder.main(["--ns2", "--clean"]) == 0
    assert not zip_path.exists() and not (tmp_path / "dist/ns2").exists()
    assert builder.ZIP_PATH.read_bytes() == b"official"
    assert (builder.DIST_DIR / "official.exe").is_file()


def test_missing_assets_only_skip_sponsor_on_test_build(monkeypatch, builder):
    calls = _mock_tools(monkeypatch, builder)
    with pytest.raises(SystemExit, match="Incomplete source archive"):
        builder.main(["--ns2"])
    assert not calls
    with pytest.raises(SystemExit, match="sponsor QR assets are required"):
        builder.main([])
    assert calls[0] == ["git", "submodule", "update", "--init", "--recursive"]
    with pytest.raises(SystemExit, match="Missing NS2 script"):
        builder.prepare_ns2_package()


def test_ns2_workflow_has_no_release_or_write_permission():
    workflow = (REPO / ".github/workflows/ns2-test.yml").read_text(encoding="utf-8")
    assert 'branches: ["ns2/advance-lab"]' in workflow and "workflow_dispatch:" in workflow
    assert "contents: read" in workflow and "persist-credentials: false" in workflow
    assert "upload-artifact@" in workflow and "build_ns2.cmd" in workflow
    assert all(x not in workflow for x in ("secrets.", "write", "gh release", "tags:"))
    assert "--ns2" in (REPO / "build_ns2.cmd").read_text(encoding="utf-8")
