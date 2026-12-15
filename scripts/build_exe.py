"""
Build script to compile the OCR application into a standalone executable (.exe or binary).

Usage:
    python scripts/build_exe.py
"""

import subprocess
import sys
from pathlib import Path

def build() -> None:
    project_root = Path(__file__).resolve().parent.parent
    spec_file = project_root / "OCRApplication.spec"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--clean",
        "--noconfirm",
        str(spec_file),
    ]

    print("Running PyInstaller:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=project_root)

if __name__ == "__main__":
    build()
