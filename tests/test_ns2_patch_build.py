"""Side-by-side Windows artifact checks with a small synthetic runtime."""
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import build_ns2_patch as patch


def put(path, data=b"test"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def setup_runtime(root):
    current = root / "dist/ns2/auto-bdsp-rng"
    put(current / patch.ORIGINAL, b"new exe")
    put(current / "_internal/python312.dll", b"new runtime")
    put(current / "script/bdsp过帧_NS2双摇杆.txt")
    put(root / "docs/NS2-Lab3-P1.txt", b"notes")
    return current


def old_zip(root):
    previous = root / "previous"
    previous.mkdir()
    return previous / f"auto-bdsp-rng-ns2-{patch.build_exe.VERSION}-lab3-windows-x64.zip"


@pytest.mark.parametrize("original", [True, False])
def test_only_sidecar_and_guide_are_uploaded(monkeypatch, tmp_path, original):
    current = setup_runtime(tmp_path)
    previous = None
    if original:
        archive = old_zip(tmp_path)
        previous = archive.parent
        with ZipFile(archive, "w") as p:
            p.writestr("auto-bdsp-rng-ns2/" + patch.ORIGINAL, b"old exe")
            p.writestr("auto-bdsp-rng-ns2/_internal/python312.dll", b"old runtime")
            p.writestr("auto-bdsp-rng-ns2/script/bdsp过帧_NS2双摇杆.txt", b"test")
    calls = []

    def smoke():
        path = patch.build_exe.DIST_DIR
        calls.append(path)
        assert patch.build_exe.EXE_NAME + ".exe" == patch.PATCH
        assert (path / patch.PATCH).read_bytes() == b"new exe"
        assert (path / patch.ORIGINAL).read_bytes() == (b"old exe" if original else b"new exe")
        assert (path / "_internal/python312.dll").read_bytes() == (b"old runtime" if original else b"new runtime")

    monkeypatch.setattr(patch.build_exe, "verify_packaged_unicode_paths", smoke)
    output = patch.stage(tmp_path, previous)
    assert len(calls) == 1
    assert {f.name for f in output.iterdir()} == {"NS2-Lab3-P1.exe", "README-P1.txt"}
    assert (output / patch.PATCH).read_bytes() == b"new exe"
    assert (output / patch.GUIDE).read_bytes() == b"notes"
    assert (current / patch.ORIGINAL).read_bytes() == b"new exe"
    assert not (current / patch.PATCH).exists()


def test_incompatible_runtime_fails_without_publishing(monkeypatch, tmp_path):
    current = setup_runtime(tmp_path)
    original = patch.build_exe.DIST_DIR, patch.build_exe.EXE_NAME, patch.build_exe.BUILD_DIR

    def fail():
        raise SystemExit("OCR mismatch")

    monkeypatch.setattr(patch.build_exe, "verify_packaged_unicode_paths", fail)
    with pytest.raises(SystemExit, match="OCR mismatch"):
        patch.stage(tmp_path)
    assert original == (patch.build_exe.DIST_DIR, patch.build_exe.EXE_NAME, patch.build_exe.BUILD_DIR)
    assert not (current / patch.PATCH).exists()
    assert not (tmp_path / "release/lab3-p1").exists()


def test_damaged_previous_download_is_not_silently_skipped(tmp_path):
    setup_runtime(tmp_path)
    archive = old_zip(tmp_path)
    with ZipFile(archive, "w") as p:
        p.writestr("auto-bdsp-rng-ns2/../bad", b"bad")
    with pytest.raises(ValueError, match="Unexpected Lab 3"):
        patch.stage(tmp_path, archive.parent)
    assert not (tmp_path / "release/lab3-p1").exists()


def test_workflow_guards_patch_artifact():
    text = (Path(__file__).resolve().parents[1] / ".github/workflows/ns2-test.yml").read_text(encoding="utf-8")
    assert text.count("continue-on-error: true") == 1
    assert "actions: read" in text and "actions/download-artifact@v4" in text
    assert 'run-id: "52446522732"' in text and "steps.lab3.outcome" in text
    assert text.index("scripts/build_ns2_patch.py") < text.index("name: ns2-lab3-p1-patch-windows-x64")
    assert "path: release/lab3-p1/" in text
