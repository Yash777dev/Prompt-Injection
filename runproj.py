"""
Prompt_Inj — Single-File Project Launcher (runproj.py)

Launches both the FastAPI backend and React Vite frontend in parallel,
verifies their readiness, automatically opens the web dashboard, and cleanly
terminates all background processes on exit (Ctrl+C).

Usage:
    python runproj.py              # Launch both services and open browser
    python runproj.py --no-browser # Launch both services without opening browser
    python runproj.py --backend-only
    python runproj.py --frontend-only
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

# Paths
ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIR = ROOT_DIR / "frontend"

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000
BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"
BACKEND_HEALTH_URL = f"{BACKEND_URL}/api/health"

FRONTEND_HOST = "127.0.0.1"
FRONTEND_PORT = 5173
FRONTEND_URL = f"http://{FRONTEND_HOST}:{FRONTEND_PORT}"

# Global subprocess references for cleanup
_processes: list[subprocess.Popen] = []


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Checks whether a local TCP port is already bound on IPv4 or IPv6."""
    for target in (host, "localhost", "::1"):
        try:
            with socket.create_connection((target, port), timeout=0.3):
                return True
        except (OSError, socket.timeout):
            pass
    return False


def kill_process_on_port(port: int) -> None:
    """Attempts to terminate whatever process is occupying a port on Windows/POSIX."""
    if platform.system() == "Windows":
        try:
            output = subprocess.check_output(
                f"netstat -ano | findstr :{port}", shell=True, text=True, stderr=subprocess.DEVNULL
            )
            pids = set()
            for line in output.strip().splitlines():
                parts = line.split()
                if len(parts) >= 5 and "LISTENING" in parts:
                    pid = parts[-1]
                    if pid.isdigit() and int(pid) != os.getpid():
                        pids.add(pid)
            for pid in pids:
                print(f"[*] Freeing port {port}: terminating process PID {pid}...")
                subprocess.run(f"taskkill /F /T /PID {pid}", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(0.5)
        except Exception:
            pass
    else:
        try:
            subprocess.run(f"fuser -k {port}/tcp", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass


def check_prerequisites() -> None:
    """Verifies that python, node, and npm are available."""
    print("=" * 72)
    print("  MULTIMODAL SECURITY GATEWAY -- SYSTEM LAUNCHER")
    print("  Hidden Prompt Injection Detection & Mitigation in LLM Agents")
    print("=" * 72)

    # Check python
    print(f"[+] Python executable: {sys.executable} ({platform.python_version()})")

    # Check node and npm
    node_path = shutil.which("node")
    npm_path = shutil.which("npm")
    if not node_path or not npm_path:
        print("[!] ERROR: Node.js and npm must be installed and added to your system PATH.")
        print("    Download Node.js from https://nodejs.org/")
        sys.exit(1)
    print(f"[+] Node executable:   {node_path}")
    print(f"[+] NPM executable:    {npm_path}")

    # Check frontend dependencies
    node_modules = FRONTEND_DIR / "node_modules"
    if not node_modules.exists():
        print("[*] Installing frontend dependencies (npm install)...")
        shell_cmd = "npm install"
        res = subprocess.run(shell_cmd, cwd=FRONTEND_DIR, shell=True)
        if res.returncode != 0:
            print("[!] ERROR: 'npm install' failed.")
            sys.exit(1)


def wait_for_port(port: int, name: str, timeout_sec: int = 30) -> bool:
    """Waits for a local port to accept TCP connections."""
    print(f"[*] Waiting for {name} on port {port}...", end="", flush=True)
    start = time.time()
    while time.time() - start < timeout_sec:
        if is_port_in_use(port):
            print(f" READY ({time.time() - start:.1f}s)")
            return True
        time.sleep(0.5)
        print(".", end="", flush=True)
    print(f" TIMEOUT ({timeout_sec}s)")
    return False


def wait_for_health_endpoint(url: str, timeout_sec: int = 20) -> bool:
    """Polls the backend health URL until it returns 200 OK."""
    start = time.time()
    while time.time() - start < timeout_sec:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "GatewayLauncher/1.0"})
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.4)
    return False


def start_backend() -> subprocess.Popen:
    """Starts the FastAPI backend uvicorn server."""
    if is_port_in_use(BACKEND_PORT):
        kill_process_on_port(BACKEND_PORT)
        time.sleep(1)

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--app-dir",
        str(BACKEND_DIR),
        "--host",
        BACKEND_HOST,
        "--port",
        str(BACKEND_PORT),
    ]

    print(f"[*] Launching FastAPI Backend on {BACKEND_URL}...")
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT_DIR,
    )
    _processes.append(proc)
    return proc


def start_frontend() -> subprocess.Popen:
    """Starts the React Vite frontend dev server."""
    if is_port_in_use(FRONTEND_PORT):
        kill_process_on_port(FRONTEND_PORT)
        time.sleep(1)

    cmd = "npm run dev"
    print(f"[*] Launching React Vite Frontend on {FRONTEND_URL}...")
    proc = subprocess.Popen(
        cmd,
        cwd=FRONTEND_DIR,
        shell=True,
    )
    _processes.append(proc)
    return proc


def cleanup() -> None:
    """Terminates all running child subprocesses."""
    print("\n[*] Shutting down gateway services...")
    for proc in _processes:
        try:
            if platform.system() == "Windows":
                subprocess.run(
                    f"taskkill /F /T /PID {proc.pid}",
                    shell=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                proc.terminate()
        except Exception:
            pass
    print("[+] All services stopped cleanly. Goodbye!\n")


def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Run the complete Multimodal Security Gateway application.")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the web browser.")
    parser.add_argument("--backend-only", action="store_true", help="Launch only the FastAPI backend server.")
    parser.add_argument("--frontend-only", action="store_true", help="Launch only the React Vite frontend server.")
    args = parser.parse_args()

    check_prerequisites()

    def signal_handler(sig, frame):
        cleanup()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        # Start backend
        if not args.frontend_only:
            start_backend()
            backend_ok = wait_for_port(BACKEND_PORT, "FastAPI Backend", timeout_sec=25)
            if backend_ok:
                wait_for_health_endpoint(BACKEND_HEALTH_URL, timeout_sec=10)

        # Start frontend
        if not args.backend_only:
            start_frontend()
            wait_for_port(FRONTEND_PORT, "Vite Frontend", timeout_sec=25)

        print("\n" + "=" * 72)
        print("  MULTIMODAL SECURITY GATEWAY IS ONLINE")
        print("=" * 72)
        if not args.frontend_only:
            print(f"  * Backend API Base:   {BACKEND_URL}")
            print(f"  * Interactive Docs:   {BACKEND_URL}/docs")
            print(f"  * Health Endpoint:    {BACKEND_HEALTH_URL}")
        if not args.backend_only:
            print(f"  * Frontend Console:   {FRONTEND_URL}")
            print("=" * 72)
            print("  Press Ctrl+C in this terminal window to stop all services.")
            print("=" * 72 + "\n")

            if not args.no_browser:
                time.sleep(0.5)
                print(f"[*] Opening {FRONTEND_URL} in your default browser...")
                webbrowser.open(FRONTEND_URL)

        # Keep main process alive monitoring children
        while True:
            time.sleep(1)
            for proc in _processes:
                ret = proc.poll()
                if ret is not None:
                    print(f"[!] A child service exited with code {ret}.")
                    cleanup()
                    sys.exit(ret)

    except KeyboardInterrupt:
        cleanup()
    except Exception as e:
        print(f"[!] Unexpected error: {e}")
        cleanup()
        sys.exit(1)


if __name__ == "__main__":
    main()
