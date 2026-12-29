"""Stage a Windows Lab 3 patch alongside the original executable, without modifying it."""
from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

if __package__:
    from . import build_exe
else:
    import build_exe


PATCH = "NS2-Lab3-P1.exe"
GUIDE = "README-P1.txt"
ORIGINAL = f"{build_exe.EXE_NAME}.exe"


def extract_lab3(previous: Path, destination: Path) -> Path:
    """Use only the named previous test build. An invalid download must fail the check."""
    source = previous / f"{build_exe.NS2_NAME}-{build_exe.VERSION}-lab3-windows-x64.zip"
    with zipfile.ZipFile(source) as archive:
        for member in archive.namelist():
            parts = PurePosixPath(member).parts
            if (not parts or parts[0] != build_exe.NS2_NAME or ".." in parts
                    or "\\" in member or ":" in member):
                raise ValueError(f"Unexpected Lab 3 archive entry: {member!r}")
        archive.extractall(destination)
    return destination / build_exe.NS2_NAME


def check_side_by_side(runtime: Path, candidate: Path, work: Path) -> None:
    # The existing smoke helper copies this installation to a Unicode path and
    # runs the image, PaddleOCR (full inference), and EasyCon OCR checks there.
    for relative in (ORIGINAL, "_internal/python312.dll", "script/bdsp过帧_NS2双摇杆.txt"):
        if not (runtime / relative).is_file():
            raise ValueError(f"Incomplete Lab 3 runtime: {relative}")
    sidecar = runtime / PATCH
    old = build_exe.DIST_DIR, build_exe.EXE_NAME, build_exe.BUILD_DIR
    with sidecar.open("xb") as out:
        try:
            with candidate.open("rb") as inp:
                shutil.copyfileobj(inp, out)
        except BaseException:
            out.close()
            sidecar.unlink()
            raise
    try:
        build_exe.DIST_DIR = runtime
        build_exe.EXE_NAME = sidecar.stem
        build_exe.BUILD_DIR = work
        build_exe.verify_packaged_unicode_paths()
    finally:
        build_exe.DIST_DIR, build_exe.EXE_NAME, build_exe.BUILD_DIR = old
        sidecar.unlink()


def stage(root: Path, previous: Path | None = None) -> Path:
    current = root / "dist/ns2" / build_exe.APP_NAME
    candidate = current / ORIGINAL
    guide = root / "docs/NS2-Lab3-P1.txt"
    output = root / "release/lab3-p1"
    for f in (candidate, guide):
        if not f.is_file() or not f.stat().st_size:
            raise FileNotFoundError(f"Missing or empty patch input: {f}")
    if output.exists() and any(x.name not in (PATCH, GUIDE) for x in output.iterdir()):
        raise ValueError("Unexpected files in the dedicated patch directory")
    base = root / "build/ns2"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix="compat-") as temporary:
        work = Path(temporary)
        if previous is not None:
            runtime = extract_lab3(previous, work)
            print("Checking P1 beside original Lab 3 on its original runtime", flush=True)
        else:
            runtime = current
            print("Checking P1 on current runtime only (previous archive unavailable)", flush=True)
        check_side_by_side(runtime, candidate, work)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate, output / PATCH)
    shutil.copy2(guide, output / GUIDE)
    print(f"Patch ready: {output} ({candidate.stat().st_size:,} executable bytes)")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, help="Directory containing the previous Lab 3 ZIP")
    args = parser.parse_args()
    build_exe.require_windows()
    stage(build_exe.ROOT, args.previous)
