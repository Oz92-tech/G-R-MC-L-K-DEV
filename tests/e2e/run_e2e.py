"""Unified E2E runner for retail_vision_mvp (Dual-Python bridge + pytest)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

E2E_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = E2E_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.e2e.helpers.server_proc import discover_python_for_module


def _resolve_pytest_python() -> Path:
    venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return venv_py
    return Path(sys.executable)


def _check_pytest_available(py_exe: Path) -> bool:
    res = subprocess.run(
        [str(py_exe), "-c", "import pytest"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return res.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run retail_vision_mvp 4-tier opaque-box E2E tests.")
    parser.add_argument(
        "--tier",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Run a specific E2E tier or all tiers.",
    )
    parser.add_argument("--api-url", default=None, help="Attach to an existing FastAPI server URL.")
    parser.add_argument("--ui-url", default=None, help="Attach to an existing Next.js UI URL.")
    parser.add_argument("--skip-ui-build", action="store_true", help="Skip `npm run build` / `tsc` gate.")
    args, extra_pytest_args = parser.parse_known_args()

    py_exe = _resolve_pytest_python()
    if not _check_pytest_available(py_exe):
        print(
            f"ERROR: `pytest` is not installed in {py_exe}.\n"
            f"Install it cleanly via:\n"
            f"  uv pip install --python \"{py_exe}\" pytest",
            file=sys.stderr,
        )
        return 2

    env = os.environ.copy()
    pptx_py = discover_python_for_module("pptx", "E2E_PPTX_PYTHON", PROJECT_ROOT)
    if pptx_py:
        env["E2E_PPTX_PYTHON"] = pptx_py
    pw_py = discover_python_for_module("playwright", "E2E_PLAYWRIGHT_PYTHON", PROJECT_ROOT)
    if pw_py:
        env["E2E_PLAYWRIGHT_PYTHON"] = pw_py

    has_explicit_target = any(
        not a.startswith("-") and ("tests" in a or ".py" in a) for a in extra_pytest_args
    )
    cmd = [str(py_exe), "-m", "pytest"]
    if not has_explicit_target:
        cmd.append(str(E2E_DIR))
    if args.tier != "all":
        cmd.extend(["-m", f"tier{args.tier}"])
    if args.api_url:
        cmd.extend(["--api-url", args.api_url])
    if args.ui_url:
        cmd.extend(["--ui-url", args.ui_url])
    if args.skip_ui_build:
        cmd.append("--skip-ui-build")
    cmd.extend(extra_pytest_args)

    print(f"[run_e2e] pytest python : {py_exe}")
    print(f"[run_e2e] pptx python   : {pptx_py or 'NOT FOUND'}")
    print(f"[run_e2e] pw python     : {pw_py or 'NOT FOUND'}")
    print(f"[run_e2e] command       : {' '.join(cmd)}")

    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, check=False)
    return int(res.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
