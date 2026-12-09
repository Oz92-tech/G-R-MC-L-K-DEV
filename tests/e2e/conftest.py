"""Pytest configuration, marker registration, and Shadow-Sandbox fixtures for E2E tests."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional

import httpx
import pytest

from tests.e2e.helpers.server_proc import (
    discover_python_for_module,
    launch_nextjs_dev,
    launch_uvicorn_sandbox,
    terminate_process_tree,
)

E2E_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = E2E_ROOT.parent.parent


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--api-url", action="store", default=None, help="Attach to existing FastAPI base URL.")
    parser.addoption("--ui-url", action="store", default=None, help="Attach to existing Next.js UI URL.")
    parser.addoption("--skip-ui-build", action="store_true", default=False, help="Skip Next.js production build check.")


def pytest_configure(config: pytest.Config) -> None:
    markers = [
        "tier1: Tier 1 happy-path category-partition tests",
        "tier2: Tier 2 boundary value analysis and negative tests",
        "tier3: Tier 3 pairwise cross-feature combination tests",
        "tier4: Tier 4 end-to-end real-world application scenarios",
        "f1: Feature Area F1 (Preserved Core API & Static UI)",
        "f2: Feature Area F2 (Zone Management & Snapshot APIs)",
        "f3: Feature Area F3 (POS CSV Upload, Validation & Summary)",
        "f4: Feature Area F4 (Cafe Mode CV, Alerts & YOLO-World)",
        "f5: Feature Area F5 (Combined CV + POS Reporting & DB Fusion)",
        "f6: Feature Area F6 (Next.js SaaS UI & Browser Polygon Editor)",
        "f7: Feature Area F7 (Turkish Entrepreneurship Pitch Deck .pptx)",
        "smoke: Quick Phase 1 compatibility smoke tests",
    ]
    for m in markers:
        config.addinivalue_line("markers", m)


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def deliverable_pptx_path(project_root: Path) -> Path:
    return project_root / "deliverables" / "Retail_Vision_AI_Pitch_Deck.pptx"


@pytest.fixture(scope="session")
def skip_ui_build(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--skip-ui-build"))


@pytest.fixture(scope="session")
def api_base_url(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    project_root: Path,
) -> Iterator[str]:
    """Return attached API URL or spawn an isolated shadow-sandbox Uvicorn server."""
    cli_url = request.config.getoption("--api-url")
    env_url = os.environ.get("E2E_API_URL")
    target_url = cli_url or env_url
    if target_url:
        yield target_url.rstrip("/")
        return

    sandbox_dir = tmp_path_factory.mktemp("rv_e2e_session_sandbox")
    managed = launch_uvicorn_sandbox(project_root=project_root, sandbox_root=sandbox_dir)
    try:
        yield managed.url
    finally:
        terminate_process_tree(managed)


@pytest.fixture(scope="session")
def api_client(api_base_url: str) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=api_base_url, timeout=180.0) as client:
        yield client


def _reset_sandbox_pos_tables(sandbox_dir: Path) -> None:
    """Ensure a fresh sandbox starts with zero POS CSV uploads so mock fallback is deterministic."""
    db_path = sandbox_dir / "data" / "processed" / "retail_analytics.db"
    if not db_path.exists():
        return
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        for table in ("pos_transactions", "pos_uploads"):
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if row:
                conn.execute(f"DELETE FROM {table}")
        conn.commit()
    finally:
        conn.close()


@pytest.fixture(scope="function")
def fresh_api_url(
    tmp_path_factory: pytest.TempPathFactory,
    project_root: Path,
) -> Iterator[str]:
    """Spawn a clean per-test isolated shadow-sandbox Uvicorn server (zero POS uploads, baseline zones)."""
    sandbox_dir = tmp_path_factory.mktemp("rv_e2e_fresh_sandbox")
    # Pre-create & sanitize POS tables if copied DB already had POS rows
    from tests.e2e.helpers.server_proc import create_shadow_sandbox

    create_shadow_sandbox(project_root, sandbox_dir)
    _reset_sandbox_pos_tables(sandbox_dir)

    managed = launch_uvicorn_sandbox(project_root=project_root, sandbox_root=sandbox_dir, skip_clone=True)
    try:
        yield managed.url
    finally:
        terminate_process_tree(managed)


@pytest.fixture(scope="function")
def fresh_api_client(fresh_api_url: str) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=fresh_api_url, timeout=180.0) as client:
        yield client


@pytest.fixture(scope="session")
def ui_base_url(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    project_root: Path,
    api_base_url: str,
) -> Iterator[str]:
    """Return attached UI URL or launch Next.js dev server bound to the sandbox API URL."""
    cli_url = request.config.getoption("--ui-url")
    env_url = os.environ.get("E2E_UI_URL")
    target_url = cli_url or env_url
    if target_url:
        yield target_url.rstrip("/")
        return

    frontend_saas_dir = project_root / "frontend_saas"
    if not frontend_saas_dir.exists():
        pytest.fail(f"Next.js SaaS frontend directory missing: {frontend_saas_dir}")

    log_dir = tmp_path_factory.mktemp("rv_e2e_next")
    managed = launch_nextjs_dev(
        frontend_saas_dir=frontend_saas_dir,
        api_base_url=api_base_url,
        log_path=log_dir / "next_dev_e2e.log",
        timeout_sec=60.0,
    )
    try:
        yield managed.url
    finally:
        terminate_process_tree(managed)


@pytest.fixture(scope="session")
def pptx_python(project_root: Path) -> str:
    py = discover_python_for_module("pptx", "E2E_PPTX_PYTHON", project_root)
    if not py:
        pytest.fail(
            "No Python interpreter with `python-pptx` (`pptx`) installed was found. "
            "Set E2E_PPTX_PYTHON or install python-pptx."
        )
    return py


@pytest.fixture(scope="session")
def playwright_python(project_root: Path) -> str:
    py = discover_python_for_module("playwright", "E2E_PLAYWRIGHT_PYTHON", project_root)
    if not py:
        pytest.fail(
            "No Python interpreter with `playwright` installed was found. "
            "Set E2E_PLAYWRIGHT_PYTHON or install playwright."
        )
    return py


@pytest.fixture(scope="session")
def run_pptx_inspector(pptx_python: str) -> Callable[[Path, bool], Dict[str, Any]]:
    script = E2E_ROOT / "helpers" / "inspect_pptx.py"

    def _run(pptx_path: Path, render_check: bool = False) -> Dict[str, Any]:
        cmd = [pptx_python, str(script), "--pptx", str(pptx_path)]
        if render_check:
            cmd.append("--render-check")
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(
                f"inspect_pptx.py failed (exit={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return json.loads(res.stdout)

    return _run


@pytest.fixture(scope="session")
def run_playwright_scenario(playwright_python: str) -> Callable[..., Dict[str, Any]]:
    script = E2E_ROOT / "helpers" / "ui_playwright_runner.py"

    def _run(
        scenario: str,
        *,
        ui_url: Optional[str] = None,
        api_url: Optional[str] = None,
        csv_path: Optional[Path] = None,
        bad_file_path: Optional[Path] = None,
        zone_name: str = "Test Reyon",
        timeout: int = 120,
    ) -> Dict[str, Any]:
        cmd = [playwright_python, str(script), "--scenario", scenario]
        if ui_url:
            cmd.extend(["--ui-url", ui_url])
        if api_url:
            cmd.extend(["--api-url", api_url])
        if csv_path:
            cmd.extend(["--csv-path", str(csv_path)])
        if bad_file_path:
            cmd.extend(["--bad-file-path", str(bad_file_path)])
        if zone_name:
            cmd.extend(["--zone-name", zone_name])
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(
                f"ui_playwright_runner.py ({scenario}) failed (exit={res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return json.loads(res.stdout)

    return _run
