"""Local, durable progress reporting for a MOAB training run.

Run with ``python -m MOAB.monitor --run-dir DIR -- COMMAND ...``.
Pass ``--resume`` to continue an interrupted or failed run directory.
The child can report milestones with ``emit(run_dir, stage, state, detail)``.
Use ``python -m MOAB.monitor watch --run-dir DIR`` to follow an existing run.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


EVENTS = "events.jsonl"
STATUS = "status.json"
LOG = "train.log"
LOCK = ".monitor.lock"
TERMINAL = {"completed", "error", "orphaned"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def emit(run_dir: str | os.PathLike[str], stage: str, state: str, detail: str = "") -> dict:
    """Append a milestone; safe to call from the training child process.

    ``state`` is one of ``started``, ``progress``, ``completed``, or ``error``.
    ``stage`` names a training phase, e.g. ``cache`` or ``epoch_3``.
    """
    if state not in {"started", "progress", "completed", "error"}:
        raise ValueError(f"Invalid state: {state}")
    if not stage or "\n" in stage:
        raise ValueError("stage must be a nonempty single line")
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    event = {
        "time": _utc_now(),
        "stage": stage,
        "state": state,
        "detail": str(detail)[:8000],
        "pid": os.getpid(),
    }
    data = (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path / EVENTS, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    return event


def _atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _pid_alive(pid: int | None) -> bool | None:
    """Return None if process access is inconclusive."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        kernel.GetExitCodeProcess.restype = ctypes.c_int
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False if ctypes.get_last_error() == 87 else None
        try:
            code = ctypes.c_ulong()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return None
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return None
    return True


class _RunLock:
    """Kernel file lock that releases if the wrapper process dies."""

    def __init__(self, path: Path):
        self.path = path
        self.file = None

    def __enter__(self):
        self.file = self.path.open("a+b")
        try:
            self.file.seek(0)
            if os.name == "nt":
                import msvcrt

                self.file.write(b"\0")
                self.file.flush()
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.file.close()
            raise RuntimeError(f"A monitor already owns {self.path.parent}") from exc
        return self

    def __exit__(self, *_):
        if self.file is not None:
            self.file.close()


class _EventReader:
    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.partial = b""

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open("rb") as file:
            file.seek(self.offset)
            chunk = file.read()
            self.offset = file.tell()
        if not chunk:
            return []
        lines = (self.partial + chunk).split(b"\n")
        self.partial = lines.pop()
        events = []
        for line in lines:
            if line:
                try:
                    events.append(json.loads(line))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    # A damaged event must not hide subsequent milestones.
                    events.append({"time": _utc_now(), "stage": "monitor", "state": "error", "detail": "Invalid event line"})
        return events


def _publish(event: dict) -> None:
    try:
        print(json.dumps(event, ensure_ascii=False), flush=True)
    except (OSError, ValueError):
        # The subscriber may close its pipe while the training child continues.
        # Replace stdout so later writes and interpreter shutdown stay harmless.
        try:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        except OSError:
            pass


def _copy_output(pipe, log_path: Path, tail: deque[str], append: bool, errors: list[str]) -> None:
    log = None
    try:
        try:
            log = log_path.open("ab" if append else "wb")
            if append:
                log.write(f"\n--- resumed {_utc_now()} ---\n".encode("utf-8"))
                log.flush()
        except OSError as exc:
            errors.append(f"Could not open/write training log: {exc}")
            if log is not None:
                log.close()
            log = None
        while True:
            line = pipe.readline()
            if not line:
                break
            tail.append(line.decode("utf-8", errors="replace").rstrip())
            if log is not None:
                try:
                    log.write(line)
                    log.flush()
                except OSError as exc:
                    errors.append(f"Could not write training log: {exc}")
                    log.close()
                    log = None
    finally:
        if log is not None:
            log.close()
        pipe.close()


def run(run_dir: Path, command: list[str], resume: bool = False) -> int:
    run_dir.mkdir(parents=True, exist_ok=True)
    if not command:
        raise ValueError("A child command is required after --")
    with _RunLock(run_dir / LOCK):
        status_path = run_dir / STATUS
        event_path = run_dir / EVENTS
        has_prior_state = status_path.exists() or event_path.exists() or (run_dir / LOG).exists()
        if has_prior_state and not resume:
            raise RuntimeError(f"Run directory already contains state: {run_dir}")
        previous = {}
        if status_path.exists():
            try:
                previous = json.loads(status_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid status file: {status_path}") from exc
        if resume and previous.get("state") == "completed":
            raise RuntimeError(f"Run already completed: {run_dir}")
        if resume and previous.get("state") in {"starting", "running", "orphaned"}:
            alive = _pid_alive(previous.get("child_pid"))
            if alive is not False:
                raise RuntimeError(f"Previous child may still be running (PID {previous.get('child_pid')}); refusing resume")
        reader = _EventReader(event_path)
        if has_prior_state and event_path.exists():
            reader.offset = event_path.stat().st_size
            with event_path.open("rb+") as file:
                if reader.offset:
                    file.seek(-1, os.SEEK_END)
                    if file.read(1) != b"\n":
                        file.write(b"\n")
                        file.flush()
                        os.fsync(file.fileno())
                        reader.offset += 1
        tail: deque[str] = deque(maxlen=25)
        log_errors: list[str] = []
        started_at = _utc_now()
        attempt = int(previous.get("attempt", 0)) + 1
        status = {
            "run_dir": str(run_dir.resolve()),
            "command": command,
            "wrapper_pid": os.getpid(),
            "child_pid": None,
            "started_at": started_at,
            "attempt": attempt,
            "updated_at": started_at,
            "state": "starting",
            "stage": "run",
            "returncode": None,
            "latest_event": None,
            "events_path": str((run_dir / EVENTS).resolve()),
            "log_path": str((run_dir / LOG).resolve()),
        }
        _atomic_json(status_path, status)
        if has_prior_state:
            emit(run_dir, "monitor", "progress", f"Resuming attempt {attempt}")
        try:
            child = subprocess.Popen(
                command,
                cwd=Path.cwd(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                bufsize=0,
            )
        except Exception as exc:
            event = emit(run_dir, "run", "error", f"Could not start child: {exc}")
            status.update(state="error", updated_at=event["time"], latest_event=event)
            _atomic_json(run_dir / STATUS, status)
            _publish(event)
            return 1
        status.update(state="running", child_pid=child.pid, updated_at=_utc_now())
        _atomic_json(run_dir / STATUS, status)
        event = emit(run_dir, "run", "started", f"Child PID {child.pid}")
        output_thread = threading.Thread(target=_copy_output, args=(child.stdout, run_dir / LOG, tail, has_prior_state, log_errors), daemon=True)
        output_thread.start()
        last_heartbeat = time.monotonic()
        while True:
            for event in reader.read():
                status.update(stage=event.get("stage", "run"), latest_event=event, updated_at=event.get("time", _utc_now()))
                _atomic_json(run_dir / STATUS, status)
                _publish(event)
            returncode = child.poll()
            if returncode is not None:
                break
            if time.monotonic() - last_heartbeat >= 5:
                status["updated_at"] = _utc_now()
                _atomic_json(run_dir / STATUS, status)
                last_heartbeat = time.monotonic()
            time.sleep(0.2)
        output_thread.join(timeout=5)
        for event in reader.read():
            status.update(stage=event.get("stage", "run"), latest_event=event, updated_at=event.get("time", _utc_now()))
            _publish(event)
        if log_errors:
            event = emit(run_dir, "monitor", "error", "; ".join(log_errors))
            status.update(log_error=event["detail"], latest_event=event, updated_at=event["time"])
            _publish(event)
        if returncode == 0:
            event = emit(run_dir, "run", "completed", "Child exited successfully")
            state = "completed"
        else:
            detail = f"Child exited with code {returncode}"
            if tail:
                detail += "\nLast log lines:\n" + "\n".join(tail)
            event = emit(run_dir, "run", "error", detail)
            state = "error"
        status.update(state=state, stage="run", returncode=returncode, latest_event=event, updated_at=event["time"])
        _atomic_json(run_dir / STATUS, status)
        _publish(event)
        return returncode if returncode else 0


def watch(run_dir: Path, poll_interval: float = 0.2) -> int:
    reader = _EventReader(run_dir / EVENTS)
    if reader.path.exists() and reader.path.stat().st_size > 65536:
        with reader.path.open("rb") as file:
            file.seek(-65536, os.SEEK_END)
            file.readline()  # Drop the first partial line.
            reader.offset = file.tell()
    initial = reader.read()
    for event in initial[-50:]:
        _publish(event)
    while True:
        for event in reader.read():
            _publish(event)
        try:
            status = json.loads((run_dir / STATUS).read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            status = {}
        if status.get("state") in TERMINAL:
            for event in reader.read():
                _publish(event)
            return int(status.get("returncode") or 0) if status["state"] == "completed" else 1
        if status.get("state") in {"starting", "running"} and _pid_alive(status.get("wrapper_pid")) is False:
            try:
                with _RunLock(run_dir / LOCK):
                    latest = json.loads((run_dir / STATUS).read_text(encoding="utf-8"))
                    if latest.get("state") in {"starting", "running"}:
                        child_alive = _pid_alive(latest.get("child_pid"))
                        detail = "Monitor wrapper stopped unexpectedly"
                        if child_alive is True:
                            detail += f"; child PID {latest['child_pid']} may still be running"
                        elif child_alive is None:
                            detail += f"; child PID {latest['child_pid']} state is unknown"
                        event = emit(run_dir, "monitor", "error", detail)
                        latest.update(state="orphaned", stage="monitor", updated_at=event["time"], latest_event=event)
                        _atomic_json(run_dir / STATUS, latest)
                        _publish(event)
                        return 2
            except (RuntimeError, FileNotFoundError, json.JSONDecodeError):
                pass
        time.sleep(poll_interval)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "watch":
        parser = argparse.ArgumentParser(description="Follow local MOAB run milestones")
        parser.add_argument("watch", nargs="?")
        parser.add_argument("--run-dir", type=Path, required=True)
        opts = parser.parse_args(args)
        return watch(opts.run_dir)
    parser = argparse.ArgumentParser(description="Launch and monitor a local MOAB training run")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted or failed run directory")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    opts = parser.parse_args(args)
    command = opts.command[1:] if opts.command and opts.command[0] == "--" else opts.command
    if not command:
        parser.error("pass a child command after --")
    try:
        return run(opts.run_dir, command, resume=opts.resume)
    except (RuntimeError, ValueError) as exc:
        print(f"monitor: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
