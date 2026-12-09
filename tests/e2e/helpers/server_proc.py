"""Windows-safe process management, shadow-sandbox cloning, and runtime discovery."""

from __future__ import annotations

import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import httpx


@dataclass
class ManagedProcess:
    proc: subprocess.Popen
    log_path: Path
    url: str
    log_handle: object


def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP port and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


def _safe_link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _copy_tree_no_cache(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".pytest_cache"),
        dirs_exist_ok=True,
    )


def _snapshot_sqlite_db(src_db: Path, dst_db: Path) -> None:
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    try:
        src_conn = sqlite3.connect(str(src_db), timeout=10.0)
        dst_conn = sqlite3.connect(str(dst_db), timeout=10.0)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
    except Exception:
        shutil.copy2(src_db, dst_db)


def create_shadow_sandbox(project_root: Path, sandbox_root: Path) -> Path:
    """Create an isolated shadow workspace so live port 8000 and repo data are untouched."""
    sandbox_root.mkdir(parents=True, exist_ok=True)

    for folder in ("backend", "cv_engine", "frontend", "configs"):
        _copy_tree_no_cache(project_root / folder, sandbox_root / folder)

    # Data tree
    (sandbox_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (sandbox_root / "data" / "processed").mkdir(parents=True, exist_ok=True)

    mock_pos = project_root / "data" / "mock_pos.json"
    if mock_pos.exists():
        shutil.copy2(mock_pos, sandbox_root / "data" / "mock_pos.json")

    # Copy processed DBs/JSONs/PNGs and hardlink processed MP4s
    processed_src = project_root / "data" / "processed"
    if processed_src.exists():
        for item in processed_src.iterdir():
            if not item.is_file():
                continue
            dst_item = sandbox_root / "data" / "processed" / item.name
            if item.suffix.lower() == ".db":
                _snapshot_sqlite_db(item, dst_item)
            elif item.suffix.lower() in {".json", ".png", ".jpg", ".jpeg"}:
                shutil.copy2(item, dst_item)
            elif item.suffix.lower() == ".mp4":
                _safe_link_or_copy(item, dst_item)

    # Hardlink raw MP4s into a real directory
    raw_src = project_root / "data" / "raw"
    if raw_src.exists():
        for item in raw_src.iterdir():
            if item.is_file() and item.suffix.lower() in {".mp4", ".avi", ".mov", ".webm", ".mkv"}:
                _safe_link_or_copy(item, sandbox_root / "data" / "raw" / item.name)

    # Hardlink model weights at project root (*.pt)
    for pt_file in project_root.glob("*.pt"):
        if pt_file.is_file():
            _safe_link_or_copy(pt_file, sandbox_root / pt_file.name)

    return sandbox_root


def spawn_logged_process(
    cmd: List[str],
    cwd: Path,
    env: Optional[Dict[str, str]],
    log_path: Path,
) -> tuple[subprocess.Popen, object]:
    """Spawn a subprocess with stdout/stderr redirected to a log file (no PIPE deadlocks)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8", errors="replace")
    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        creationflags=creationflags,
    )
    return proc, log_handle


def _read_log_tail(log_path: Path, max_chars: int = 3000) -> str:
    if not log_path.exists():
        return "<no log file>"
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return text[-max_chars:]


def poll_http_ready(
    url: str,
    timeout_sec: float = 30.0,
    interval: float = 0.25,
    proc: Optional[subprocess.Popen] = None,
    log_path: Optional[Path] = None,
) -> None:
    """Poll HTTP endpoint until status 200 or fail early if process exits."""
    deadline = time.monotonic() + timeout_sec
    last_err: Optional[str] = None
    with httpx.Client(timeout=3.0) as client:
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                tail = _read_log_tail(log_path) if log_path else ""
                raise RuntimeError(
                    f"Process exited prematurely with code {proc.returncode} while waiting for {url}.\nLog tail:\n{tail}"
                )
            try:
                resp = client.get(url)
                if resp.status_code == 200:
                    return
                last_err = f"HTTP {resp.status_code}"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(interval)

    tail = _read_log_tail(log_path) if log_path else ""
    raise TimeoutError(
        f"Timed out after {timeout_sec}s waiting for {url} (last error: {last_err}).\nLog tail:\n{tail}"
    )


def terminate_process_tree(managed: ManagedProcess, timeout: float = 5.0) -> None:
    """Cleanly terminate a subprocess and its Windows child tree."""
    proc = managed.proc
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                if sys.platform == "win32":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                else:
                    proc.kill()
                proc.wait(timeout=3.0)
        elif sys.platform == "win32":
            # Ensure no orphan grandchildren remain even if parent exited
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
    finally:
        try:
            managed.log_handle.close()
        except Exception:
            pass


def launch_uvicorn_sandbox(
    project_root: Path,
    sandbox_root: Path,
    python_exe: Optional[str] = None,
    timeout_sec: float = 30.0,
    skip_clone: bool = False,
) -> ManagedProcess:
    """Clone workspace into sandbox_root and launch uvicorn on a free port."""
    if not skip_clone:
        create_shadow_sandbox(project_root, sandbox_root)
    port = find_free_port()
    py = python_exe or sys.executable
    log_path = sandbox_root / "uvicorn_e2e.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(sandbox_root)
    env["PYTHONUTF8"] = "1"
    cmd = [
        py,
        "-m",
        "uvicorn",
        "backend.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc, log_handle = spawn_logged_process(cmd, cwd=sandbox_root, env=env, log_path=log_path)
    base_url = f"http://127.0.0.1:{port}"
    managed = ManagedProcess(proc=proc, log_path=log_path, url=base_url, log_handle=log_handle)
    try:
        poll_http_ready(f"{base_url}/api/v1/health", timeout_sec=timeout_sec, proc=proc, log_path=log_path)
    except Exception:
        terminate_process_tree(managed)
        raise
    return managed


def launch_nextjs_dev(
    frontend_saas_dir: Path,
    api_base_url: str,
    log_path: Path,
    timeout_sec: float = 60.0,
) -> ManagedProcess:
    """Launch Next.js dev server bound to 127.0.0.1:<free_port> pointing at api_base_url."""
    next_bin = frontend_saas_dir / "node_modules" / "next" / "dist" / "bin" / "next"
    if not next_bin.exists():
        raise FileNotFoundError(
            f"Next.js binary not found at {next_bin}. Has `npm install` / M3 been completed?"
        )
    node_exe = shutil.which("node")
    if not node_exe:
        raise FileNotFoundError("`node` executable not found on PATH.")

    port = find_free_port()
    env = os.environ.copy()
    env["NEXT_PUBLIC_API_URL"] = api_base_url
    env["PORT"] = str(port)
    env["HOSTNAME"] = "127.0.0.1"
    env["NEXT_TELEMETRY_DISABLED"] = "1"

    cmd = [node_exe, str(next_bin), "dev", "-p", str(port), "-H", "127.0.0.1"]
    proc, log_handle = spawn_logged_process(cmd, cwd=frontend_saas_dir, env=env, log_path=log_path)
    ui_url = f"http://127.0.0.1:{port}"
    managed = ManagedProcess(proc=proc, log_path=log_path, url=ui_url, log_handle=log_handle)
    try:
        poll_http_ready(ui_url, timeout_sec=timeout_sec, interval=0.5, proc=proc, log_path=log_path)
    except Exception:
        terminate_process_tree(managed)
        raise
    return managed


def resolve_npm_cmd() -> str:
    """Resolve npm executable safely on Windows (prefer npm.cmd)."""
    if sys.platform == "win32":
        return shutil.which("npm.cmd") or shutil.which("npm") or "npm.cmd"
    return shutil.which("npm") or "npm"


def resolve_npx_cmd() -> str:
    """Resolve npx executable safely on Windows (prefer npx.cmd)."""
    if sys.platform == "win32":
        return shutil.which("npx.cmd") or shutil.which("npx") or "npx.cmd"
    return shutil.which("npx") or "npx"


def _is_windows_apps_stub(path_str: str) -> bool:
    return "windowsapps" in path_str.replace("/", "\\").lower()


def _python_has_module(python_exe: str, module_name: str) -> bool:
    if not python_exe or _is_windows_apps_stub(python_exe):
        return False
    p = Path(python_exe)
    if not p.exists():
        return False
    try:
        res = subprocess.run(
            [str(p), "-c", f"import {module_name}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def discover_python_for_module(
    module_name: str,
    env_var: str,
    project_root: Optional[Path] = None,
) -> Optional[str]:
    """Discover a Python interpreter capable of importing `module_name`, skipping WindowsApps stubs."""
    candidates: List[str] = []

    explicit = os.environ.get(env_var)
    if explicit:
        candidates.append(explicit)

    aux = os.environ.get("E2E_AUX_PYTHON")
    if aux:
        candidates.append(aux)

    if project_root is not None:
        venv_py = project_root / ".venv" / "Scripts" / "python.exe"
        candidates.append(str(venv_py))

    candidates.append(sys.executable)

    local_py312 = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python312" / "python.exe"
    candidates.append(str(local_py312))

    # Check PATH python executables (avoiding WindowsApps)
    which_py = shutil.which("python")
    if which_py:
        candidates.append(which_py)
    if sys.platform == "win32":
        try:
            where_out = subprocess.check_output(["where.exe", "python"], text=True, stderr=subprocess.DEVNULL)
            for line in where_out.splitlines():
                line = line.strip()
                if line:
                    candidates.append(line)
        except Exception:
            pass

    seen: set[str] = set()
    for cand in candidates:
        norm = str(Path(cand)).lower()
        if norm in seen:
            continue
        seen.add(norm)
        if _python_has_module(cand, module_name):
            return str(Path(cand))
    return None
