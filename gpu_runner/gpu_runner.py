#!/usr/bin/env python3
"""gpu-runner: remote user-space GPU job runner (single file, Python 3.8+ stdlib)."""

from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import pwd
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

VERSION = "0.1.0"
TERMINAL_STATES = frozenset({"succeeded", "failed", "killed", "timeout"})
PRIVILEGE_TOKENS = frozenset({"sudo", "su", "doas", "pkexec"})
TOOL_NAMES = {
    "gpus": "gpu_status",
    "ps": "gpu_ps",
    "status": "gpu_status",
    "logs": "gpu_logs",
    "submit": "gpu_submit",
    "watch": "gpu_watch",
    "alerts": "gpu_alerts",
    "kill": "gpu_kill",
    "results": "gpu_results",
    "_watch": "gpu_watch",
}

GPU_QUERY_FIELDS = (
    "index,uuid,name,memory.total,memory.used,memory.free,"
    "utilization.gpu,temperature.gpu,power.draw,power.limit"
)
COMPUTE_APPS_QUERY_FIELDS = "pid,used_memory,gpu_uuid"
TMUX_PANES_FORMAT = (
    "#{session_name}\t#{window_index}.#{pane_index}\t#{pane_pid}\t#{pane_current_command}"
)


class RunnerError(Exception):
    """Domain error carrying an envelope error code, message and retryability."""

    def __init__(self, code, message, retryable=False, run_id=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.run_id = run_id


def envelope(tool, data, run_id=None):
    return {"ok": True, "tool": tool, "run_id": run_id, "data": data, "error": None}


def error_envelope(tool, code, message, run_id=None, retryable=False):
    return {
        "ok": False,
        "tool": tool,
        "run_id": run_id,
        "data": None,
        "error": {"code": code, "message": message, "retryable": retryable},
    }


def contains_privilege_command(cmd):
    """Lexical guard: reject commands naming a privilege-escalation tool.

    Tokens are extracted with a permissive regex, then reduced to their
    basename so paths such as /usr/bin/sudo are still caught. Err on the
    side of rejecting.
    """
    for token in re.findall(r"[A-Za-z0-9_./-]+", cmd):
        if os.path.basename(token).lower() in PRIVILEGE_TOKENS:
            return True
    return False


def ensure_not_root(euid=None):
    if euid is None:
        euid = os.geteuid()
    if euid == 0:
        raise RunnerError("GUARD_DENIED", "refusing to run as root", retryable=False)
    return None


def validate_workdir(path):
    p = Path(path)
    if not p.is_absolute() or str(p) == "/":
        raise RunnerError("GUARD_DENIED", "workdir must be an absolute path other than '/'")
    return p


def atomic_write_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def read_json(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pid_alive(pid):
    """Return True iff the process exists and is not a zombie."""
    if pid is None:
        return False
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:
        with open("/proc/%d/stat" % pid, "r", encoding="utf-8", errors="replace") as f:
            stat = f.read()
        rparen = stat.rfind(")")
        if rparen != -1 and stat[rparen + 1:].lstrip().startswith("Z"):
            return False
    except OSError:
        pass
    return True


_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _validate_run_id(run_id):
    """Validate a run id against path traversal and shell-hostile values."""
    if (
        not isinstance(run_id, str)
        or not run_id
        or run_id in (".", "..")
        or ".." in run_id
        or "/" in run_id
        or "\\" in run_id
        or not _RUN_ID_RE.fullmatch(run_id)
    ):
        raise RunnerError(
            "BAD_REQUEST", "invalid run id: %r" % (run_id,)
        )
    return run_id


def is_run_finished(root, run_id):
    """A run is finished when status.json is missing, terminal, or its pid is dead."""
    try:
        _validate_run_id(run_id)
    except RunnerError:
        return True
    run_dir = Path(root) / "runs" / run_id
    status = None
    try:
        status = read_json(run_dir / "status.json")
    except (OSError, ValueError):
        status = None
    if not isinstance(status, dict):
        return True
    if status.get("state") in TERMINAL_STATES:
        return True
    pid = status.get("pid")
    if pid is None:
        try:
            raw = (run_dir / "pid").read_text(encoding="utf-8").strip()
            pid = int(raw) if raw else None
        except (OSError, ValueError):
            pid = None
    return not pid_alive(pid)


def _read_lock(path):
    try:
        data = read_json(path)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _lock_path(root, idx):
    return Path(root) / "locks" / ("gpu_%d.lock" % int(idx))


CORRUPT_LOCK_GRACE_SEC = 5.0


def _corrupt_lock_is_stale(path):
    """A corrupt/incomplete lock is stale only after the grace period."""
    try:
        age = time.time() - Path(path).stat().st_mtime
    except OSError:
        return True
    return age > CORRUPT_LOCK_GRACE_SEC


def _lock_is_stale(root, path, lock, run_id):
    """Whether an existing lock may be reclaimed.

    A lock is stale when its owner run is finished. When the owner run has no
    status.json yet, the submit may still be in flight, so only reclaim it if
    the pid recorded in the lock itself is dead. An unparseable lock is only
    treated as stale once it is older than CORRUPT_LOCK_GRACE_SEC, so a
    reader can never reclaim a lock that is mid-publish.
    """
    if lock is None:
        return _corrupt_lock_is_stale(path)
    owner = lock.get("run_id")
    if not isinstance(owner, str) or not owner:
        return _corrupt_lock_is_stale(path)
    if owner == run_id:
        return False
    if not is_run_finished(root, owner):
        return False
    status_path = Path(root) / "runs" / str(owner) / "status.json"
    if status_path.exists():
        return True
    return not pid_alive(lock.get("pid"))


def try_acquire_gpu_locks(root, gpu_indices, run_id):
    """Acquire exclusive per-GPU lock files atomically; roll back on conflict."""
    root = Path(root)
    (root / "locks").mkdir(parents=True, exist_ok=True)
    acquired = []
    for idx in gpu_indices:
        path = _lock_path(root, idx)
        payload = {
            "run_id": run_id,
            "pid": os.getpid(),
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        ok = False
        for _attempt in range(2):
            tmp = path.with_name(
                ".%s.tmp.%d.%s" % (path.name, os.getpid(), uuid.uuid4().hex)
            )
            try:
                fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o664)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f)
                try:
                    os.link(str(tmp), str(path))
                    ok = True
                except FileExistsError:
                    lock = _read_lock(path)
                    if not _lock_is_stale(root, path, lock, run_id):
                        break
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
                    continue
                except OSError:
                    # Filesystem without hardlinks: fall back to O_EXCL create.
                    try:
                        fd2 = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o664)
                    except FileExistsError:
                        lock = _read_lock(path)
                        if not _lock_is_stale(root, path, lock, run_id):
                            break
                        try:
                            path.unlink()
                        except FileNotFoundError:
                            pass
                        continue
                    with os.fdopen(fd2, "w", encoding="utf-8") as f:
                        json.dump(payload, f)
                    ok = True
                break
            finally:
                try:
                    tmp.unlink()
                except OSError:
                    pass
        if not ok:
            release_gpu_locks(root, acquired, run_id=run_id)
            return []
        acquired.append(idx)
    return acquired


def release_gpu_locks(root, gpu_indices, run_id=None):
    """Release locks for gpu_indices, only when owned by run_id (or run_id is None)."""
    root = Path(root)
    for idx in gpu_indices:
        path = _lock_path(root, idx)
        lock = _read_lock(path)
        if lock is None:
            if not path.exists():
                continue
            if run_id is not None:
                continue
        elif run_id is not None and lock.get("run_id") != run_id:
            continue
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def select_gpus(gpus, root, explicit_ids, count, min_free_mb, run_id):
    """Select and lock GPUs, either explicit indices or best free memory."""
    by_index = {}
    for gpu in gpus:
        idx = gpu.get("index")
        if idx is not None:
            by_index[idx] = gpu
    if explicit_ids is not None:
        for idx in explicit_ids:
            if idx not in by_index:
                raise RunnerError(
                    "NOT_FOUND", "GPU %s not found" % idx, retryable=False, run_id=run_id
                )
        for idx in explicit_ids:
            free = by_index[idx].get("mem_free_mb")
            if free is None or free < min_free_mb:
                raise RunnerError(
                    "GPU_BUSY",
                    "GPU %d has insufficient free memory (%s MB < %d MB)"
                    % (idx, free, min_free_mb),
                    retryable=True,
                    run_id=run_id,
                )
        candidates = list(explicit_ids)
    else:
        eligible = [
            g
            for g in gpus
            if g.get("mem_free_mb") is not None and g["mem_free_mb"] >= min_free_mb
        ]
        eligible.sort(
            key=lambda g: (
                -g["mem_free_mb"],
                g.get("util_gpu_pct") if g.get("util_gpu_pct") is not None else 101,
                g.get("index", 0),
            )
        )
        candidates = [g["index"] for g in eligible[:count]]
        if len(candidates) < count:
            raise RunnerError(
                "GPU_BUSY",
                "not enough GPUs with >= %d MB free (need %d, found %d)"
                % (min_free_mb, count, len(candidates)),
                retryable=True,
                run_id=run_id,
            )
    locked = try_acquire_gpu_locks(root, candidates, run_id)
    if len(locked) != len(candidates):
        raise RunnerError(
            "GPU_BUSY",
            "GPU lock conflict for %s" % ", ".join(str(i) for i in candidates),
            retryable=True,
            run_id=run_id,
        )
    return locked


def run_command(cmd, timeout=15):
    """Run a subprocess and capture text output. Module-level so tests can patch it."""
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )


def _clean(field):
    value = field.strip()
    if not value or value in ("[N/A]", "N/A", "[Not Supported]"):
        return None
    return value


def _to_int(field):
    value = _clean(field)
    if value is None:
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def _to_float(field):
    value = _clean(field)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_gpu_csv(text):
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    gpus = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cols = line.split(",")
        if len(cols) < 10:
            continue
        index = _to_int(cols[0])
        if index is None:
            continue
        gpus.append(
            {
                "index": index,
                "uuid": _clean(cols[1]),
                "name": cols[2].strip(),
                "mem_total_mb": _to_int(cols[3]),
                "mem_used_mb": _to_int(cols[4]),
                "mem_free_mb": _to_int(cols[5]),
                "util_gpu_pct": _to_int(cols[6]),
                "temperature_c": _to_int(cols[7]),
                "power_draw_w": _to_float(cols[8]),
                "power_limit_w": _to_float(cols[9]),
            }
        )
    return gpus


def parse_compute_apps_csv(text):
    """Parse `nvidia-smi --query-compute-apps=... --format=csv,noheader,nounits` output."""
    apps = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cols = line.split(",")
        if len(cols) < 3:
            continue
        pid = _to_int(cols[0])
        if pid is None:
            continue
        apps.append(
            {
                "pid": pid,
                "used_mem_mb": _to_int(cols[1]),
                "gpu_uuid": cols[2].strip(),
            }
        )
    return apps


def _proc_info(pid):
    """Best-effort /proc lookup for a process: cmdline and owning user."""
    cmd = None
    user = None
    try:
        with open("/proc/%d/cmdline" % int(pid), "rb") as f:
            raw = f.read()
        parts = [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]
        if parts:
            cmd = " ".join(parts)
    except (OSError, ValueError):
        pass
    try:
        with open("/proc/%d/status" % int(pid), "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Uid:"):
                    uid = int(line.split()[1])
                    try:
                        user = pwd.getpwuid(uid).pw_name
                    except KeyError:
                        user = str(uid)
                    break
    except (OSError, ValueError, IndexError):
        pass
    return {"cmd": cmd, "user": user}


def attach_gpu_processes(gpus, apps, proc_info):
    """Attach compute-app process entries to each gpu dict in place (by gpu uuid)."""
    by_uuid = {}
    for gpu in gpus:
        gpu["processes"] = []
        if gpu.get("uuid"):
            by_uuid[gpu["uuid"]] = gpu
    for app in apps:
        gpu = by_uuid.get(app.get("gpu_uuid"))
        if gpu is None:
            continue
        try:
            info = proc_info(app["pid"]) or {}
        except Exception:
            info = {}
        gpu["processes"].append(
            {
                "pid": app["pid"],
                "used_mem_mb": app.get("used_mem_mb"),
                "cmd": info.get("cmd"),
                "user": info.get("user"),
            }
        )
    return None


def query_gpus():
    """Query nvidia-smi for GPU metrics and compute processes."""
    gpu_cmd = [
        "nvidia-smi",
        "--query-gpu=" + GPU_QUERY_FIELDS,
        "--format=csv,noheader,nounits",
    ]
    try:
        res = run_command(gpu_cmd)
    except FileNotFoundError:
        raise RunnerError("GPU_QUERY_ERROR", "nvidia-smi not found", retryable=True)
    except subprocess.TimeoutExpired:
        raise RunnerError("GPU_QUERY_ERROR", "nvidia-smi timed out", retryable=True)
    except OSError as e:
        raise RunnerError("GPU_QUERY_ERROR", "failed to run nvidia-smi: %s" % e, retryable=True)
    if res.returncode != 0:
        raise RunnerError(
            "GPU_QUERY_ERROR",
            "nvidia-smi failed: %s" % (res.stderr or "").strip(),
            retryable=True,
        )
    try:
        gpus = parse_gpu_csv(res.stdout or "")
    except Exception as e:
        raise RunnerError("GPU_QUERY_ERROR", "cannot parse nvidia-smi output: %s" % e, retryable=True)
    if not gpus:
        raise RunnerError("GPU_QUERY_ERROR", "no GPU data from nvidia-smi", retryable=True)

    apps = []
    try:
        apps_res = run_command(
            [
                "nvidia-smi",
                "--query-compute-apps=" + COMPUTE_APPS_QUERY_FIELDS,
                "--format=csv,noheader,nounits",
            ]
        )
        if apps_res.returncode == 0:
            apps = parse_compute_apps_csv(apps_res.stdout or "")
    except Exception:
        apps = []
    attach_gpu_processes(gpus, apps, _proc_info)
    return gpus


def parse_tmux_sessions(text):
    """Parse `tmux list-sessions -F '#{session_name}'` output."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def parse_tmux_panes(text):
    """Parse `tmux list-panes -a` output with session, window.pane, pid, command."""
    panes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) < 4:
            continue
        window_pane = cols[1].split(".")
        if len(window_pane) != 2:
            continue
        try:
            window = int(window_pane[0])
            pane = int(window_pane[1])
            pane_pid = int(cols[2])
        except ValueError:
            continue
        panes.append(
            {
                "session": cols[0],
                "window": window,
                "pane": pane,
                "pane_pid": pane_pid,
                "current_command": cols[3],
            }
        )
    return panes


def cmd_gpus(args, root):
    gpus = query_gpus()
    return envelope("gpu_status", {"gpus": gpus})


def _collect_tmux_panes():
    """Return (tmux_available, sessions, panes-with-tail). Never raises."""
    try:
        sess_res = run_command(["tmux", "list-sessions", "-F", "#{session_name}"])
        panes_res = run_command(["tmux", "list-panes", "-a", "-F", TMUX_PANES_FORMAT])
    except (OSError, subprocess.SubprocessError):
        return False, [], []
    if sess_res.returncode != 0 or panes_res.returncode != 0:
        return False, [], []
    sessions = parse_tmux_sessions(sess_res.stdout or "")
    panes = parse_tmux_panes(panes_res.stdout or "")
    for pane in panes:
        target = "%s:%d.%d" % (pane["session"], pane["window"], pane["pane"])
        try:
            cap_res = run_command(["tmux", "capture-pane", "-p", "-t", target, "-S", "-30"])
        except (OSError, subprocess.SubprocessError):
            return False, [], []
        if cap_res.returncode != 0:
            return False, [], []
        pane["tail"] = (cap_res.stdout or "").splitlines()
    return True, sessions, panes


def _read_proc_environ(pid):
    """Read /proc/<pid>/environ as text; None when unavailable."""
    try:
        with open("/proc/%d/environ" % int(pid), "rb") as f:
            raw = f.read()
    except (OSError, ValueError):
        return None
    return raw.decode("utf-8", "replace")


def _read_proc_cmdline(pid):
    """Read /proc/<pid>/cmdline as a single string; None when unavailable."""
    try:
        with open("/proc/%d/cmdline" % int(pid), "rb") as f:
            raw = f.read()
    except (OSError, ValueError):
        return None
    parts = [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]
    return " ".join(parts) if parts else None


def _read_ppid_map():
    """Return {pid: ppid} for all visible processes; never raises."""
    mapping = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return mapping
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open("/proc/%d/stat" % pid, "r", encoding="utf-8", errors="replace") as f:
                stat = f.read()
        except OSError:
            continue
        rparen = stat.rfind(")")
        if rparen == -1:
            continue
        fields = stat[rparen + 1:].split()
        if len(fields) < 2:
            continue
        try:
            mapping[pid] = int(fields[1])
        except ValueError:
            continue
    return mapping


def _run_id_from_run_dir(root, value, active_run_ids):
    """Match a RUN_DIR value against <root>/runs/<run_id> for active runs."""
    if not value:
        return None
    runs_root = Path(os.path.normpath(str(Path(root) / "runs")))
    try:
        candidate = Path(os.path.normpath(value))
    except (TypeError, ValueError):
        return None
    pairs = [(candidate, runs_root)]
    try:
        pairs.append((candidate.resolve(), runs_root.resolve()))
    except (OSError, RuntimeError):
        pass
    for cand, rroot in pairs:
        if cand.parent == rroot and cand.name in active_run_ids:
            return cand.name
    return None


def resolve_managed_run(root, pid, environ_text=None, cmdline_text=None,
                        ppid_map=None, managed_by_pid=None, active_run_ids=None):
    """Resolve which active (non-terminal) run owns process pid, or None.

    Checks, in order: exact pid match against run status/pid file; RUN_DIR in
    /proc/<pid>/environ; the run id appearing in /proc/<pid>/cmdline; and the
    pid being a descendant of a run's root pid. The process readers are
    injectable for tests.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    root = Path(root)
    if managed_by_pid is None or active_run_ids is None:
        disk_map, disk_active = _list_active_runs(root)
        if managed_by_pid is None:
            managed_by_pid = disk_map
        if active_run_ids is None:
            active_run_ids = disk_active
    active_run_ids = set(active_run_ids)
    if not active_run_ids and not managed_by_pid:
        return None
    exact = managed_by_pid.get(pid)
    if exact is not None:
        return exact
    if environ_text is None:
        environ_text = _read_proc_environ(pid)
    if environ_text:
        for entry in re.split(r"[\0\n]", environ_text):
            if entry.startswith("RUN_DIR="):
                rid = _run_id_from_run_dir(root, entry[len("RUN_DIR="):], active_run_ids)
                if rid is not None:
                    return rid
    if cmdline_text is None:
        cmdline_text = _read_proc_cmdline(pid)
    if cmdline_text and active_run_ids:
        for rid in sorted(active_run_ids):
            if rid in cmdline_text:
                return rid
    if ppid_map is None:
        ppid_map = _read_ppid_map()
    if managed_by_pid and ppid_map:
        seen = set()
        cur = pid
        while cur not in seen:
            seen.add(cur)
            parent = ppid_map.get(cur)
            if not isinstance(parent, int) or isinstance(parent, bool) or parent <= 1:
                break
            rid = managed_by_pid.get(parent)
            if rid is not None:
                return rid
            cur = parent
    return None


def cmd_ps(args, root):
    tmux_available, sessions, panes = _collect_tmux_panes()
    managed_by_pid, active_run_ids = _list_active_runs(root)
    ppid_map = None
    gpu_processes = []
    for gpu in query_gpus():
        for proc in gpu.get("processes", []):
            entry = dict(proc)
            entry["gpu_index"] = gpu.get("index")
            entry["gpu_uuid"] = gpu.get("uuid")
            pid = proc.get("pid")
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
                if ppid_map is None:
                    ppid_map = _read_ppid_map()
                run_id = resolve_managed_run(
                    root,
                    pid,
                    ppid_map=ppid_map,
                    managed_by_pid=managed_by_pid,
                    active_run_ids=active_run_ids,
                )
            else:
                run_id = None
            entry["managed"] = run_id is not None
            entry["run_id"] = run_id
            gpu_processes.append(entry)
    return envelope(
        "gpu_ps",
        {
            "tmux_available": tmux_available,
            "sessions": sessions,
            "tmux": panes,
            "gpu_processes": gpu_processes,
        },
    )


def run_dir(root, run_id):
    _validate_run_id(run_id)
    return Path(root) / "runs" / run_id


def read_status(root, run_id):
    try:
        status = read_json(run_dir(root, run_id) / "status.json")
    except (OSError, ValueError):
        return None
    return status if isinstance(status, dict) else None


def is_terminal(status):
    return isinstance(status, dict) and status.get("state") in TERMINAL_STATES


def _list_active_runs(root):
    """Return (pid -> run_id, set of run ids) for non-terminal runs; never raises."""
    runs = Path(root) / "runs"
    mapping = {}
    active = set()
    if not runs.is_dir():
        return mapping, active
    try:
        entries = list(runs.iterdir())
    except OSError:
        return mapping, active
    for rd in entries:
        if not rd.is_dir():
            continue
        try:
            status = read_json(rd / "status.json")
        except (OSError, ValueError):
            continue
        if not isinstance(status, dict) or is_terminal(status):
            continue
        active.add(rd.name)
        pid = status.get("pid")
        if isinstance(pid, bool) or not isinstance(pid, int):
            try:
                raw = (rd / "pid").read_text(encoding="utf-8").strip()
                pid = int(raw) if raw else None
            except (OSError, ValueError):
                pid = None
        if pid is None:
            continue
        mapping[pid] = rd.name
    return mapping, active


def managed_run_map(root):
    """Map pid -> run_id for non-terminal runs under root/runs; never raises."""
    return _list_active_runs(root)[0]


def read_exit_code(rd):
    try:
        raw = (Path(rd) / "exit_code").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def tmux_session_exists(session):
    if not session:
        return False
    try:
        res = run_command(["tmux", "has-session", "-t", "=" + str(session)])
    except (OSError, subprocess.SubprocessError):
        return False
    return getattr(res, "returncode", 1) == 0


def _signal_pid(pid, sig, process_group=True):
    """Send sig to pid.

    With process_group=True (run sessions, whose pid is the session/pg
    leader) signal the whole process group. With process_group=False (manual
    --pid targets) only signal the group when pid is itself the group leader;
    otherwise signal the single process so unrelated group members survive.
    """
    try:
        pgid = os.getpgid(pid)
    except OSError:
        pgid = None
    try:
        if process_group:
            if pgid is not None:
                os.killpg(pgid, sig)
            else:
                os.kill(pid, sig)
        else:
            if pgid is not None and pgid == pid:
                os.killpg(pgid, sig)
            else:
                os.kill(pid, sig)
        return True
    except OSError:
        return False


def stop_run_processes(pid, tmux_session, grace=5.0, process_group=True):
    """Stop a run's tmux session and process group; never raises.

    Returns True when something was found and signalled, False otherwise.
    """
    stopped = False
    if tmux_session and tmux_session_exists(tmux_session):
        try:
            run_command(["tmux", "kill-session", "-t", "=" + str(tmux_session)])
            stopped = True
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        pid = int(pid) if pid is not None else None
    except (TypeError, ValueError):
        pid = None
    alive = pid is not None and pid > 0 and pid_alive(pid)
    if alive:
        if _signal_pid(pid, signal.SIGTERM, process_group=process_group):
            stopped = True
        try:
            grace = max(0.0, float(grace))
        except (TypeError, ValueError):
            grace = 0.0
        deadline = time.time() + grace
        while alive and time.time() < deadline:
            time.sleep(min(0.05, max(0.0, deadline - time.time())))
            alive = pid_alive(pid)
        if alive:
            _signal_pid(pid, signal.SIGKILL, process_group=process_group)
    return stopped


def _to_float_or_none(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result:  # NaN
        return None
    return result


def _resolve_pid(status, rd):
    pid = status.get("pid")
    if pid is None:
        try:
            raw = (rd / "pid").read_text(encoding="utf-8").strip()
            pid = int(raw) if raw else None
        except (OSError, ValueError):
            pid = None
    return pid


def refresh_run_state(root, run_id, now=None):
    """Refresh a run's state from pid/tmux/exit_code and persist terminal transitions."""
    root = Path(root)
    rd = run_dir(root, run_id)
    status = read_status(root, run_id)
    if status is None:
        raise RunnerError("NOT_FOUND", "run %s not found" % run_id, run_id=run_id)
    if is_terminal(status):
        return status
    try:
        meta = read_json(rd / "meta.json")
    except (OSError, ValueError):
        meta = None
    if not isinstance(meta, dict):
        meta = {}
    if now is None:
        now = time.time()

    pid = _resolve_pid(status, rd)
    session = status.get("tmux_session")
    timeout_sec = _to_float_or_none(meta.get("timeout_sec"))
    started_epoch = _to_float_or_none(status.get("started_epoch"))

    state = None
    reason = None
    if (
        timeout_sec is not None
        and started_epoch is not None
        and timeout_sec > 0
        and now - started_epoch >= timeout_sec
    ):
        stop_run_processes(pid, session)
        state = "timeout"
        reason = "timeout_exceeded"
    else:
        if pid is not None:
            alive = pid_alive(pid) and (not session or tmux_session_exists(session))
        else:
            alive = bool(session) and tmux_session_exists(session)
        if alive:
            return status
        exit_code = read_exit_code(rd)
        if exit_code == 0:
            state = "succeeded"
        elif exit_code is not None:
            state = "failed"
        else:
            state = "failed"
            reason = "process_disappeared"

    status["state"] = state
    if reason is not None:
        status["reason"] = reason
    else:
        status.pop("reason", None)
    ended = datetime.fromtimestamp(float(now), timezone.utc).isoformat()
    status["ended_at"] = ended
    exit_code = read_exit_code(rd)
    if exit_code is not None:
        status["exit_code"] = exit_code
    gpu_ids = meta.get("gpu_ids")
    if not isinstance(gpu_ids, (list, tuple)):
        gpu_ids = []
    release_gpu_locks(root, gpu_ids, run_id=run_id)
    atomic_write_json(rd / "status.json", status)
    return status


def cmd_status(args, root):
    if getattr(args, "gpus", False):
        return cmd_gpus(args, root)
    root = Path(root)
    run_id = getattr(args, "run_id", None)
    if run_id:
        st = refresh_run_state(root, run_id)
        try:
            meta = read_json(run_dir(root, run_id) / "meta.json")
        except (OSError, ValueError):
            meta = None
        if not isinstance(meta, dict):
            meta = {}
        return envelope("gpu_status", {"status": st, "meta": meta}, run_id=run_id)
    limit = getattr(args, "limit", None)
    if limit is None:
        limit = 20
    runs_root = root / "runs"
    names = []
    if runs_root.is_dir():
        names = sorted(
            (p.name for p in runs_root.iterdir() if p.is_dir()),
            reverse=True,
        )
    runs = []
    for name in names[: max(0, int(limit))]:
        try:
            runs.append(refresh_run_state(root, name))
        except (RunnerError, OSError, ValueError):
            continue
    return envelope("gpu_status", {"runs": runs})


def tail_lines(path, lines, offset=None):
    """Read log lines from path, optionally incrementally from a byte offset.

    Returns {"lines": list[str], "offset": int, "size": int} where offset is
    the new byte position (end of file) to pass back as offset next time.
    """
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        return {"lines": [], "offset": 0, "size": 0}
    try:
        lines = int(lines)
    except (TypeError, ValueError):
        lines = 0
    if lines < 0:
        lines = 0
    try:
        with open(path, "rb") as f:
            if offset is not None:
                try:
                    start = int(offset)
                except (TypeError, ValueError):
                    start = 0
                start = max(0, min(start, size))
                f.seek(start)
                raw = f.read()
                return {
                    "lines": raw.decode("utf-8", errors="replace").splitlines(),
                    "offset": size,
                    "size": size,
                }
            raw = f.read()
    except OSError:
        return {"lines": [], "offset": 0, "size": 0}
    text_lines = raw.decode("utf-8", errors="replace").splitlines()
    if lines:
        text_lines = text_lines[-lines:]
    else:
        text_lines = []
    return {"lines": text_lines, "offset": size, "size": size}


def parse_metrics_lines(lines):
    """Parse JSONL metric lines; non-JSON or non-object lines are kept as {"raw": ...}."""
    out = []
    for line in lines:
        if not isinstance(line, str):
            continue
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            out.append(parsed)
        else:
            out.append({"raw": stripped})
    return out


def capture_tmux_pane(session, lines):
    """Capture the visible scrollback of a tmux session read-only (no send-keys)."""
    try:
        res = run_command(
            [
                "tmux",
                "capture-pane",
                "-p",
                "-t",
                "=" + str(session),
                "-S",
                "-" + str(int(lines)),
            ]
        )
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise RunnerError("TMUX_ERROR", "failed to capture tmux pane: %s" % e, retryable=True)
    if getattr(res, "returncode", 0) not in (0, None):
        stderr = (getattr(res, "stderr", None) or "").strip()
        raise RunnerError(
            "NOT_FOUND",
            "tmux capture-pane failed for session %s: %s" % (session, stderr),
            retryable=False,
        )
    return (getattr(res, "stdout", None) or "").splitlines()


def make_run_id(project, now=None):
    """Build a sortable run id: YYYYMMDD_HHMMSS_<safe_project>_<hex6>."""
    if now is None:
        now = datetime.now()
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", str(project or "")).strip("_-")
    if not safe:
        safe = "run"
    safe = safe[:32]
    return "%s_%s_%s" % (now.strftime("%Y%m%d_%H%M%S"), safe, uuid.uuid4().hex[:6])


def build_cmd_script(rd, workdir, gpu_ids, conda_env, cmd):
    """Render the bash script tmux runs for a job (cmd.sh contents)."""
    rd_s = shlex.quote(str(rd))
    workdir_s = shlex.quote(str(workdir))
    gpus_csv = shlex.quote(",".join(str(int(i)) for i in gpu_ids))
    env_s = shlex.quote(str(conda_env))
    cmd_s = shlex.quote(str(cmd))
    stderr_q = shlex.quote(str(Path(rd) / "stderr.log"))
    exit_q = shlex.quote(str(Path(rd) / "exit_code"))
    cd_fail = (
        "{ printf 'gpu-runner setup error: cd failed: %%s\\n' %s >> %s; "
        "echo 96 > %s; exit 96; }" % (workdir_s, stderr_q, exit_q)
    )
    conda_fail = (
        "{ printf 'gpu-runner setup error: conda activate %%s failed\\n' %s >> %s; "
        "echo 97 > %s; exit 97; }" % (env_s, stderr_q, exit_q)
    )
    lines = [
        "#!/bin/bash",
        "set -uo pipefail",
        "cd %s || %s" % (workdir_s, cd_fail),
        "export CUDA_VISIBLE_DEVICES=%s" % gpus_csv,
        "export PYTHONUNBUFFERED=1",
        "export RUN_DIR=%s" % rd_s,
        'source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate %s || %s'
        % (env_s, conda_fail),
        "echo $$ > %s" % shlex.quote(str(Path(rd) / "pid")),
        "bash -c %s > %s 2> %s" % (
            cmd_s,
            shlex.quote(str(Path(rd) / "stdout.log")),
            shlex.quote(str(Path(rd) / "stderr.log")),
        ),
        "rc=$?",
        "echo $rc > %s" % shlex.quote(str(Path(rd) / "exit_code")),
        "exit $rc",
    ]
    return "\n".join(lines) + "\n"


def spawn_tmux_session(session, script_path):
    """Start a detached tmux session running script_path; raise RuntimeError on failure."""
    cmd = [
        "tmux", "new-session", "-d", "-s", str(session),
        "--", "/bin/bash", str(script_path),
    ]
    try:
        res = run_command(cmd)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError("failed to launch tmux session %s: %s" % (session, e))
    returncode = getattr(res, "returncode", 0)
    if returncode not in (0, None):
        stderr = (getattr(res, "stderr", None) or "").strip()
        raise RuntimeError(
            "tmux new-session failed for %s (rc=%s): %s" % (session, returncode, stderr)
        )
    return None


def submit_job(root, project, cmd, workdir, conda_env="idr", explicit_gpus=None,
               count=1, min_free_mb=4096, timeout_sec=3600):
    """Select and lock GPUs, create the run dir, and launch the job in tmux."""
    ensure_not_root()
    if contains_privilege_command(cmd):
        raise RunnerError(
            "GUARD_DENIED", "refusing to submit privilege-escalation command"
        )
    workdir_path = validate_workdir(workdir)
    if explicit_gpus is not None and len(explicit_gpus) == 0:
        raise RunnerError(
            "BAD_REQUEST", "--gpus must specify at least one GPU index"
        )
    try:
        count_int = int(count)
    except (TypeError, ValueError):
        raise RunnerError("BAD_REQUEST", "--count must be a positive integer")
    if count_int <= 0:
        raise RunnerError("BAD_REQUEST", "--count must be > 0")
    count = count_int
    root = Path(root)
    run_id = make_run_id(project)
    gpus = query_gpus()
    gpu_ids = select_gpus(
        gpus, root, explicit_gpus, count, min_free_mb, run_id
    )
    rd = run_dir(root, run_id)
    session = "gpu_" + run_id[-6:]
    started_epoch = time.time()
    try:
        rd.mkdir(parents=True, exist_ok=True)
        script = build_cmd_script(rd, workdir_path, gpu_ids, conda_env, cmd)
        script_path = rd / "cmd.sh"
        script_path.write_text(script, encoding="utf-8")
        os.chmod(str(script_path), 0o755)
        meta = {
            "run_id": run_id,
            "project": project,
            "cmd": cmd,
            "workdir": str(workdir_path),
            "conda_env": conda_env,
            "gpu_ids": gpu_ids,
            "timeout_sec": timeout_sec,
            "tmux_session": session,
            "created_at": datetime.fromtimestamp(started_epoch, timezone.utc).isoformat(),
        }
        atomic_write_json(rd / "meta.json", meta)
        status = {
            "run_id": run_id,
            "state": "running",
            "pid": None,
            "tmux_session": session,
            "gpu_ids": gpu_ids,
            "started_epoch": started_epoch,
            "started_at": datetime.fromtimestamp(started_epoch, timezone.utc).isoformat(),
        }
        atomic_write_json(rd / "status.json", status)
    except Exception:
        release_gpu_locks(root, gpu_ids, run_id=run_id)
        raise
    try:
        spawn_tmux_session(session, script_path)
    except Exception as e:
        release_gpu_locks(root, gpu_ids, run_id=run_id)
        status["state"] = "failed"
        status["reason"] = "spawn_failed"
        status["error"] = str(e)
        status["ended_at"] = datetime.now(timezone.utc).isoformat()
        try:
            atomic_write_json(rd / "status.json", status)
        except Exception:
            pass
        raise RunnerError(
            "SPAWN_ERROR", "failed to launch tmux session: %s" % e,
            retryable=True, run_id=run_id,
        )
    return envelope(
        "gpu_submit",
        {
            "run_id": run_id,
            "pid": None,
            "tmux_session": session,
            "gpu_ids": gpu_ids,
            "run_dir": str(rd),
        },
        run_id=run_id,
    )


def _parse_gpu_arg(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        try:
            return [int(v) for v in value]
        except (TypeError, ValueError):
            raise RunnerError("BAD_REQUEST", "invalid --gpus value: %r" % (value,))
    text = str(value).strip()
    if not text:
        raise RunnerError(
            "BAD_REQUEST", "--gpus must specify at least one GPU index: %r" % (value,)
        )
    try:
        parsed = [int(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError:
        raise RunnerError("BAD_REQUEST", "invalid --gpus value: %r" % (value,))
    if not parsed:
        raise RunnerError(
            "BAD_REQUEST", "--gpus must specify at least one GPU index: %r" % (value,)
        )
    return parsed


def cmd_submit(args, root):
    explicit_gpus = _parse_gpu_arg(getattr(args, "gpus", None))
    count = getattr(args, "count", None)
    min_free_mb = getattr(args, "min_free_mb", None)
    timeout_sec = getattr(args, "timeout", None)
    return submit_job(
        Path(root),
        args.project,
        args.cmd,
        args.workdir,
        conda_env=getattr(args, "conda_env", None) or "idr",
        explicit_gpus=explicit_gpus,
        count=1 if count is None else int(count),
        min_free_mb=4096 if min_free_mb is None else int(min_free_mb),
        timeout_sec=3600 if timeout_sec is None else int(timeout_sec),
    )


def cmd_logs(args, root):
    root = Path(root)
    stream = getattr(args, "stream", None) or "stdout"
    lines = getattr(args, "lines", None)
    if lines is None:
        lines = 100
    offset = getattr(args, "offset", None)
    metrics = bool(getattr(args, "metrics", False))
    tmux_session = getattr(args, "tmux_session", None)
    run_id = getattr(args, "run_id", None) or None

    if tmux_session:
        captured = capture_tmux_pane(tmux_session, lines)
        return envelope(
            "gpu_logs",
            {
                "file": "tmux:%s" % tmux_session,
                "offset": 0,
                "size": 0,
                "lines": captured,
                "metrics": None,
            },
            run_id=run_id,
        )
    if stream == "pane":
        raise RunnerError(
            "BAD_REQUEST", "--stream pane requires --tmux-session", run_id=run_id
        )
    if not run_id:
        raise RunnerError("BAD_REQUEST", "logs requires --run-id or --tmux-session")

    rd = run_dir(root, run_id)
    if not rd.is_dir():
        raise RunnerError("NOT_FOUND", "run %s not found" % run_id, run_id=run_id)
    if (rd / "status.json").exists():
        refresh_run_state(root, run_id)

    if metrics:
        filename = "metrics.jsonl"
    elif stream == "stderr":
        filename = "stderr.log"
    else:
        filename = "stdout.log"
    path = rd / filename
    result = tail_lines(path, lines, offset=offset)
    parsed = parse_metrics_lines(result["lines"]) if metrics else None
    return envelope(
        "gpu_logs",
        {
            "file": str(path),
            "offset": result["offset"],
            "size": result["size"],
            "lines": result["lines"],
            "metrics": parsed,
        },
        run_id=run_id,
    )


@dataclass
class WatchConfig:
    interval: float = 30.0
    stall_sec: float = 600.0
    max_seconds: float = 7200.0
    disk_warn_pct: float = 90.0


_WATCH_LOG_PATTERNS = (
    ("oom", re.compile(r"CUDA out of memory", re.IGNORECASE)),
    ("traceback", re.compile(r"Traceback \(most recent call last\)")),
    (
        "non_finite",
        re.compile(
            r"\b(?:loss|acc|val|metric)\w*\s*[:=]\s*(?:nan|inf)\b", re.IGNORECASE
        ),
    ),
)
_WATCH_LOG_MESSAGES = {
    "oom": "CUDA out of memory detected in log",
    "traceback": "Python traceback detected in log",
    "non_finite": "non-finite value detected in log",
}


def _truncate_evidence(text, limit=200):
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return text[:limit] if len(text) > limit else text


def detect_log_events(text):
    """Detect alert-worthy patterns in a log chunk; each type appears at most once."""
    if not text or not isinstance(text, str):
        return []
    events = []
    for event_type, pattern in _WATCH_LOG_PATTERNS:
        if pattern.search(text):
            events.append(event_type)
    return events


def _match_evidence(text, pattern):
    if not text:
        return ""
    for line in text.splitlines():
        if pattern.search(line):
            return _truncate_evidence(line.strip())
    return ""


def _has_non_finite_value(value):
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_has_non_finite_value(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_non_finite_value(v) for v in value)
    return False


def has_non_finite_metrics(records):
    """Return True if any nested float in the metric records is NaN/Inf."""
    if not records:
        return False
    for record in records:
        if _has_non_finite_value(record):
            return True
    return False


def _first_non_finite_record(records):
    for record in records or []:
        if _has_non_finite_value(record):
            return record
    return None


def evaluate_watch_sample(
    state,
    exit_code,
    log_mtime,
    new_log_text,
    metrics_records,
    disk_pct,
    now,
    stall_sec,
    already_stalled,
    disk_warn_pct=90.0,
):
    """Evaluate one watcher sample and return (events, stalled_now)."""
    events = []
    text = new_log_text if isinstance(new_log_text, str) else ""
    terminal = state in TERMINAL_STATES

    if terminal:
        if state == "succeeded" or exit_code == 0:
            events.append(
                {
                    "type": "finished",
                    "message": "run %s finished with exit_code 0" % state,
                    "evidence": "",
                }
            )
        else:
            events.append(
                {
                    "type": "exit_nonzero",
                    "message": "run %s with exit_code %s" % (state, exit_code),
                    "evidence": "exit_code=%s" % exit_code,
                }
            )

    stalled_now = already_stalled
    if not terminal and log_mtime is not None and (now - log_mtime) > stall_sec:
        if not already_stalled:
            events.append(
                {
                    "type": "stalled",
                    "message": "no log update for %.1f seconds (threshold %.1f)"
                    % (now - log_mtime, stall_sec),
                    "evidence": "log_mtime=%.1f" % log_mtime,
                }
            )
        stalled_now = True

    for event_type in detect_log_events(text):
        pattern = next(
            (p for t, p in _WATCH_LOG_PATTERNS if t == event_type), None
        )
        evidence = _match_evidence(text, pattern) if pattern is not None else ""
        if not evidence:
            evidence = _truncate_evidence(text.strip())
        events.append(
            {
                "type": event_type,
                "message": _WATCH_LOG_MESSAGES.get(event_type, event_type),
                "evidence": evidence,
            }
        )

    metrics_list = metrics_records or []
    if has_non_finite_metrics(metrics_list) and not any(
        e["type"] == "non_finite" for e in events
    ):
        offending = _first_non_finite_record(metrics_list)
        events.append(
            {
                "type": "non_finite",
                "message": "non-finite metric value detected",
                "evidence": _truncate_evidence(
                    json.dumps(offending, default=str, sort_keys=True)
                ),
            }
        )

    if disk_pct is not None and disk_pct >= disk_warn_pct:
        events.append(
            {
                "type": "disk_high",
                "message": "disk usage %.1f%% >= %.1f%%" % (disk_pct, disk_warn_pct),
                "evidence": "disk_pct=%.1f" % disk_pct,
            }
        )

    return events, stalled_now


def append_alert(rd, alert):
    """Append one alert record as a JSON line to <run_dir>/alerts.jsonl."""
    rd = Path(rd)
    record = {
        "ts": alert.get("ts") or datetime.now(timezone.utc).isoformat(),
        "type": alert.get("type"),
        "run_id": alert.get("run_id") or rd.name,
    }
    for key, value in alert.items():
        if key not in record:
            record[key] = value
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with open(rd / "alerts.jsonl", "a", encoding="utf-8") as f:
        f.write(line)


def _parse_alert_lines(lines):
    out = []
    for line in lines:
        if not isinstance(line, str):
            continue
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            out.append(parsed)
        else:
            out.append({"raw": stripped})
    return out


def read_alerts(root, run_id, after_offset=None):
    """Read alerts.jsonl incrementally, mirroring tail_lines' offset protocol."""
    path = run_dir(Path(root), run_id) / "alerts.jsonl"
    try:
        size = path.stat().st_size
    except OSError:
        return {"alerts": [], "offset": 0, "size": 0}
    try:
        with open(path, "rb") as f:
            if after_offset is not None:
                try:
                    start = int(after_offset)
                except (TypeError, ValueError):
                    start = 0
                start = max(0, min(start, size))
                f.seek(start)
            raw = f.read()
    except OSError:
        return {"alerts": [], "offset": 0, "size": 0}
    alerts = _parse_alert_lines(raw.decode("utf-8", errors="replace").splitlines())
    return {"alerts": alerts, "offset": size, "size": size}


def _watcher_pid_path(root, run_id):
    _validate_run_id(run_id)
    return Path(root) / "watchers" / ("%s.pid" % run_id)


def _read_pid_file(path):
    try:
        raw = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        pid = int(raw)
    except ValueError:
        return None
    return pid if pid > 0 else None


def _validate_watch_config(config, run_id=None):
    try:
        interval = float(config.interval)
        stall_sec = float(config.stall_sec)
        max_seconds = float(config.max_seconds)
        float(config.disk_warn_pct)
    except (TypeError, ValueError):
        raise RunnerError(
            "BAD_REQUEST", "watch config values must be numbers", run_id=run_id
        )
    if interval <= 0:
        raise RunnerError("BAD_REQUEST", "interval must be > 0", run_id=run_id)
    if stall_sec < 0:
        raise RunnerError("BAD_REQUEST", "stall_sec must be >= 0", run_id=run_id)
    if max_seconds <= 0:
        raise RunnerError("BAD_REQUEST", "max_seconds must be > 0", run_id=run_id)


def start_watcher(root, run_id, config):
    """Launch a detached watcher process for one run; returns its pid."""
    root = Path(root)
    _validate_watch_config(config, run_id=run_id)
    watchers_dir = root / "watchers"
    watchers_dir.mkdir(parents=True, exist_ok=True)
    pid_path = _watcher_pid_path(root, run_id)
    existing = _read_pid_file(pid_path)
    if existing is not None and pid_alive(existing):
        raise RunnerError(
            "ALREADY_WATCHING",
            "watcher already running for run %s (pid %s)" % (run_id, existing),
            retryable=False,
            run_id=run_id,
        )
    if pid_path.exists():
        try:
            pid_path.unlink()
        except OSError:
            pass
    cmd = [
        sys.executable,
        __file__,
        "--root",
        str(root),
        "_watch",
        "--run-id",
        run_id,
        "--interval",
        str(float(config.interval)),
        "--stall-sec",
        str(float(config.stall_sec)),
        "--max-seconds",
        str(float(config.max_seconds)),
        "--disk-warn-pct",
        str(float(config.disk_warn_pct)),
    ]
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise RunnerError(
            "SPAWN_ERROR", "failed to start watcher: %s" % e, retryable=True, run_id=run_id
        )
    pid_path.write_text(str(proc.pid), encoding="utf-8")
    return proc.pid


def _cleanup_watcher_pid(root, run_id, own_pid=None):
    path = _watcher_pid_path(root, run_id)
    pid = _read_pid_file(path)
    if pid is None:
        return
    if own_pid is not None and pid != int(own_pid):
        return
    try:
        path.unlink()
    except OSError:
        pass


def watch_loop(root, run_id, config):
    """Sample a run until terminal state or max_seconds, appending alerts."""
    root = Path(root)
    rd = run_dir(root, run_id)
    _validate_watch_config(config, run_id=run_id)
    deadline = time.time() + float(config.max_seconds)
    offsets = {}
    for _name in ("stdout.log", "stderr.log", "metrics.jsonl"):
        try:
            offsets[_name] = (rd / _name).stat().st_size
        except OSError:
            offsets[_name] = 0
    stall_sec = float(config.stall_sec)
    disk_warn_pct = float(config.disk_warn_pct)
    stalled = False
    disk_high_active = False
    try:
        while True:
            status = refresh_run_state(root, run_id)
            state = status.get("state") if isinstance(status, dict) else None
            exit_code = status.get("exit_code") if isinstance(status, dict) else None

            new_parts = []
            log_mtime = None
            for name in ("stdout.log", "stderr.log"):
                log_path = rd / name
                try:
                    mtime = log_path.stat().st_mtime
                except OSError:
                    mtime = None
                if mtime is not None:
                    log_mtime = mtime if log_mtime is None else max(log_mtime, mtime)
                chunk = tail_lines(log_path, 0, offset=offsets[name])
                offsets[name] = chunk["offset"]
                if chunk["lines"]:
                    new_parts.append("\n".join(chunk["lines"]))
            new_log_text = "\n".join(new_parts)

            metrics_chunk = tail_lines(
                rd / "metrics.jsonl", 0, offset=offsets["metrics.jsonl"]
            )
            offsets["metrics.jsonl"] = metrics_chunk["offset"]
            new_metrics = parse_metrics_lines(metrics_chunk["lines"])

            try:
                usage = shutil.disk_usage(rd)
                disk_pct = (usage.used / usage.total * 100.0) if usage.total else 0.0
            except OSError:
                disk_pct = 0.0

            now = time.time()
            if log_mtime is not None and (now - log_mtime) <= stall_sec:
                stalled = False
            events, stalled = evaluate_watch_sample(
                state,
                exit_code,
                log_mtime,
                new_log_text,
                new_metrics,
                disk_pct,
                now,
                stall_sec,
                stalled,
                disk_warn_pct=disk_warn_pct,
            )
            for event in events:
                if event.get("type") == "disk_high":
                    if disk_high_active:
                        continue
                    disk_high_active = True
                append_alert(rd, event)
            if disk_pct < disk_warn_pct:
                disk_high_active = False

            if state in TERMINAL_STATES:
                break
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            time.sleep(min(float(config.interval), remaining))
    finally:
        _cleanup_watcher_pid(root, run_id, os.getpid())


def _watch_config_from_args(args):
    def _num(name, default):
        value = getattr(args, name, None)
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            raise RunnerError("BAD_REQUEST", "%s must be a number" % name)

    return WatchConfig(
        interval=_num("interval", 30.0),
        stall_sec=_num("stall_sec", 600.0),
        max_seconds=_num("max_seconds", 7200.0),
        disk_warn_pct=_num("disk_warn_pct", 90.0),
    )


def cmd_watch(args, root):
    root = Path(root)
    run_id = getattr(args, "run_id", None)
    if not run_id:
        raise RunnerError("BAD_REQUEST", "watch requires --run-id")
    rd = run_dir(root, run_id)
    if not rd.is_dir():
        raise RunnerError("NOT_FOUND", "run %s not found" % run_id, run_id=run_id)
    config = _watch_config_from_args(args)
    _validate_watch_config(config, run_id=run_id)
    pid = start_watcher(root, run_id, config)
    return envelope(
        "gpu_watch",
        {
            "run_id": run_id,
            "watcher_pid": pid,
            "interval": config.interval,
            "stall_sec": config.stall_sec,
            "max_seconds": config.max_seconds,
            "disk_warn_pct": config.disk_warn_pct,
        },
        run_id=run_id,
    )


def cmd_alerts(args, root):
    root = Path(root)
    run_id = getattr(args, "run_id", None)
    if not run_id:
        raise RunnerError("BAD_REQUEST", "alerts requires --run-id")
    after_offset = getattr(args, "after_offset", None)
    data = read_alerts(root, run_id, after_offset=after_offset)
    return envelope("gpu_alerts", data, run_id=run_id)


def _stop_watcher(root, run_id, grace):
    """Stop a run's watcher process (if any) and remove its pid file."""
    path = _watcher_pid_path(root, run_id)
    wpid = _read_pid_file(path)
    stopped = False
    if wpid is not None and pid_alive(wpid):
        if _signal_pid(wpid, signal.SIGTERM):
            stopped = True
        try:
            grace = max(0.0, float(grace))
        except (TypeError, ValueError):
            grace = 0.0
        deadline = time.time() + grace
        alive = pid_alive(wpid)
        while alive and time.time() < deadline:
            time.sleep(min(0.05, max(0.0, deadline - time.time())))
            alive = pid_alive(wpid)
        if alive:
            _signal_pid(wpid, signal.SIGKILL)
    _cleanup_watcher_pid(root, run_id)
    return stopped


def cmd_kill(args, root):
    root = Path(root)
    run_id = getattr(args, "run_id", None) or ""
    tmux_session = getattr(args, "tmux_session", None) or ""
    pid = getattr(args, "pid", None)
    grace = getattr(args, "grace", None)
    if grace is None:
        grace = 5.0
    try:
        grace = max(0.0, float(grace))
    except (TypeError, ValueError):
        grace = 5.0

    if run_id:
        status = read_status(root, run_id)
        if status is None:
            raise RunnerError("NOT_FOUND", "run %s not found" % run_id, run_id=run_id)
        rd = run_dir(root, run_id)
        try:
            meta = read_json(rd / "meta.json")
        except (OSError, ValueError):
            meta = None
        if not isinstance(meta, dict):
            meta = {}
        gpu_ids = meta.get("gpu_ids")
        if not isinstance(gpu_ids, (list, tuple)):
            gpu_ids = []
        if is_terminal(status):
            watcher_stopped = _stop_watcher(root, run_id, grace)
            release_gpu_locks(root, gpu_ids, run_id=run_id)
            return envelope(
                "gpu_kill",
                {
                    "state": status.get("state"),
                    "run_id": run_id,
                    "already_terminal": True,
                    "stopped": bool(watcher_stopped),
                    "status": status,
                },
                run_id=run_id,
            )
        s_pid = _resolve_pid(status, rd)
        s_session = status.get("tmux_session") or ""
        stopped = stop_run_processes(s_pid, s_session, grace)
        _stop_watcher(root, run_id, grace)
        release_gpu_locks(root, gpu_ids, run_id=run_id)
        status["state"] = "killed"
        status["ended_at"] = datetime.fromtimestamp(time.time(), timezone.utc).isoformat()
        atomic_write_json(rd / "status.json", status)
        return envelope(
            "gpu_kill",
            {
                "state": "killed",
                "run_id": run_id,
                "stopped": bool(stopped),
                "status": status,
            },
            run_id=run_id,
        )

    if tmux_session:
        try:
            res = run_command(["tmux", "kill-session", "-t", "=" + str(tmux_session)])
        except (OSError, subprocess.SubprocessError) as e:
            raise RunnerError(
                "NOT_FOUND",
                "tmux session %s not found or failed to kill: %s" % (tmux_session, e),
            )
        rc = getattr(res, "returncode", 0)
        if isinstance(rc, int) and rc != 0:
            raise RunnerError(
                "NOT_FOUND",
                "tmux session %s not found or failed to kill" % tmux_session,
            )
        return envelope(
            "gpu_kill",
            {"state": "killed", "tmux_session": tmux_session},
            run_id=None,
        )

    if pid is not None and str(pid).strip() != "":
        try:
            pid_int = int(pid)
        except (TypeError, ValueError):
            raise RunnerError("BAD_REQUEST", "invalid --pid: %r" % (pid,))
        stopped = stop_run_processes(pid_int, None, grace, process_group=False)
        if not stopped:
            raise RunnerError("NOT_FOUND", "pid %s not found" % pid_int)
        return envelope(
            "gpu_kill",
            {"state": "killed", "pid": pid_int, "stopped": True},
            run_id=None,
        )

    raise RunnerError("NOT_FOUND", "kill requires --run-id, --tmux-session or --pid")


def _list_run_files(rd):
    files = []
    try:
        entries = list(Path(rd).iterdir())
    except OSError:
        entries = []
    for p in entries:
        try:
            if not p.is_file():
                continue
            st = p.stat()
        except OSError:
            continue
        files.append({"name": p.name, "size": st.st_size, "mtime": st.st_mtime})
    files.sort(key=lambda item: item["name"])
    return files


def _last_valid_metric(rd):
    path = Path(rd) / "metrics.jsonl"
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    parsed = parse_metrics_lines(raw.splitlines())
    for item in reversed(parsed):
        if isinstance(item, dict) and not (
            len(item) == 1 and "raw" in item
        ):
            return item
    return None


def collect_results(root, run_id, limit=50, since=None):
    root = Path(root)
    rd = run_dir(root, run_id)
    if not rd.is_dir():
        raise RunnerError("NOT_FOUND", "run %s not found" % run_id, run_id=run_id)
    try:
        status = read_status(root, run_id)
    except (OSError, ValueError):
        status = None
    try:
        meta = read_json(rd / "meta.json")
    except (OSError, ValueError):
        meta = None
    if not isinstance(meta, dict):
        meta = {}

    cutoff = since
    if cutoff is None and isinstance(status, dict):
        cutoff = _to_float_or_none(status.get("started_epoch"))
    if cutoff is not None:
        cutoff = _to_float_or_none(cutoff)
    try:
        limit = max(0, int(limit))
    except (TypeError, ValueError):
        limit = 50

    run_files = _list_run_files(rd)

    workdir = meta.get("workdir")
    recent = []
    if isinstance(workdir, str) and workdir and os.path.isdir(workdir):
        for dirpath, _dirnames, filenames in os.walk(workdir):
            for name in filenames:
                full = os.path.join(dirpath, name)
                try:
                    st = os.stat(full)
                except OSError:
                    continue
                if cutoff is not None and st.st_mtime < cutoff:
                    continue
                recent.append(
                    {
                        "name": name,
                        "path": full,
                        "size": st.st_size,
                        "mtime": st.st_mtime,
                    }
                )
        recent.sort(key=lambda item: item["mtime"], reverse=True)
        recent = recent[:limit]

    return {
        "run_id": run_id,
        "status": status,
        "meta": meta,
        "run_files": run_files,
        "workdir": workdir if isinstance(workdir, str) else None,
        "workdir_recent": recent,
        "last_metric": _last_valid_metric(rd),
    }


def cmd_results(args, root):
    root = Path(root)
    run_id = getattr(args, "run_id", None)
    if not run_id:
        raise RunnerError("BAD_REQUEST", "results requires --run-id")
    limit = getattr(args, "limit", None)
    if limit is None:
        limit = 50
    since = getattr(args, "since", None)
    data = collect_results(root, run_id, limit=limit, since=since)
    return envelope("gpu_results", data, run_id=run_id)


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="gpu-runner",
        description="user-space GPU job runner (no root, JSON envelopes on stdout)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("GPU_RUNNER_ROOT", str(Path.home() / ".gpu_agent"))),
        help="data root directory (default: $GPU_RUNNER_ROOT or ~/.gpu_agent)",
    )
    sub = parser.add_subparsers(
        dest="command", metavar="{version,gpus,ps,status,logs,submit,watch,alerts,kill,results}"
    )
    sub.add_parser("version", help="print version and runtime info")
    sub.add_parser("gpus", help="show GPU metrics and compute processes")
    sub.add_parser("ps", help="list tmux sessions/panes and GPU processes")
    p_status = sub.add_parser("status", help="show GPU or run status")
    p_status.add_argument("--gpus", action="store_true", help="equivalent to gpus")
    p_status.add_argument("--run-id", default=None, help="refresh and show one run")
    p_status.add_argument("--limit", type=int, default=20, help="max runs to list")
    p_logs = sub.add_parser("logs", help="read run logs or tmux pane output")
    p_logs.add_argument("--run-id", default=None, help="run id to read logs for")
    p_logs.add_argument("--tmux-session", default=None, help="tmux session to capture")
    p_logs.add_argument(
        "--stream",
        choices=("stdout", "stderr", "pane"),
        default="stdout",
        help="log stream to read (default: stdout)",
    )
    p_logs.add_argument("--metrics", action="store_true", help="read and parse metrics.jsonl")
    p_logs.add_argument("--lines", type=int, default=100, help="number of trailing lines")
    p_logs.add_argument("--offset", type=int, default=None, help="byte offset for incremental read")
    p_submit = sub.add_parser("submit", help="submit a job to a GPU via tmux")
    p_submit.add_argument("--project", required=True, help="project name")
    p_submit.add_argument("--cmd", required=True, help="command to run")
    p_submit.add_argument("--workdir", required=True, help="absolute working directory")
    p_submit.add_argument("--conda-env", default="idr", help="conda env (default: idr)")
    p_submit.add_argument("--gpus", default=None, help="comma-separated GPU indices")
    p_submit.add_argument("--count", type=int, default=1, help="number of GPUs")
    p_submit.add_argument("--min-free-mb", type=int, default=4096, help="min free MB per GPU")
    p_submit.add_argument("--timeout", type=int, default=3600, help="timeout seconds")
    p_watch = sub.add_parser("watch", help="start a detached watcher for a run")
    p_watch.add_argument("--run-id", required=True, help="run id to watch")
    p_watch.add_argument(
        "--interval", type=float, default=30.0, help="poll interval seconds (default: 30)"
    )
    p_watch.add_argument(
        "--stall-sec",
        type=float,
        default=600.0,
        help="log stall threshold seconds (default: 600)",
    )
    p_watch.add_argument(
        "--max-seconds",
        type=float,
        default=7200.0,
        help="max watcher lifetime seconds (default: 7200)",
    )
    p_watch.add_argument(
        "--disk-warn-pct",
        type=float,
        default=90.0,
        help="disk usage warning threshold percent (default: 90)",
    )
    p_alerts = sub.add_parser("alerts", help="read alerts for a run")
    p_alerts.add_argument("--run-id", required=True, help="run id to read alerts for")
    p_alerts.add_argument(
        "--after-offset",
        type=int,
        default=None,
        help="byte offset of the previous alerts read",
    )
    p_kill = sub.add_parser("kill", help="stop a run, tmux session or pid")
    p_kill.add_argument("--run-id", default=None, help="run id to stop")
    p_kill.add_argument("--tmux-session", default=None, help="tmux session to kill")
    p_kill.add_argument("--pid", type=int, default=None, help="process group pid to stop")
    p_kill.add_argument("--grace", type=float, default=5.0, help="SIGTERM grace seconds")
    p_results = sub.add_parser("results", help="collect run results and recent workdir files")
    p_results.add_argument("--run-id", default=None, help="run id to collect results for")
    p_results.add_argument(
        "--since", type=float, default=None, help="only files modified at/after this epoch"
    )
    p_results.add_argument("--limit", type=int, default=50, help="max recent files to list")
    p_hidden = sub.add_parser("_watch")
    p_hidden.add_argument("--run-id", required=True)
    p_hidden.add_argument("--interval", type=float, default=30.0)
    p_hidden.add_argument("--stall-sec", type=float, default=600.0)
    p_hidden.add_argument("--max-seconds", type=float, default=7200.0)
    p_hidden.add_argument("--disk-warn-pct", type=float, default=90.0)
    return parser


def _cmd_version(root):
    return envelope(
        "version",
        {
            "version": VERSION,
            "python": sys.version.split()[0],
            "root": str(root),
            "user": getpass.getuser(),
            "euid": os.geteuid(),
        },
    )


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    tool = TOOL_NAMES.get(args.command, args.command or "gpu_runner")
    try:
        ensure_not_root()
        if args.command is None:
            print(json.dumps(error_envelope(tool, "BAD_REQUEST", "no command given")))
            return 1
        if args.command == "version":
            print(json.dumps(_cmd_version(args.root)))
            return 0
        if args.command == "gpus":
            out = cmd_gpus(args, args.root)
            print(json.dumps(out))
            return 0 if out.get("ok") else 1
        if args.command == "ps":
            out = cmd_ps(args, args.root)
            print(json.dumps(out))
            return 0 if out.get("ok") else 1
        if args.command == "status":
            out = cmd_status(args, args.root)
            print(json.dumps(out))
            return 0 if out.get("ok") else 1
        if args.command == "logs":
            out = cmd_logs(args, args.root)
            print(json.dumps(out))
            return 0 if out.get("ok") else 1
        if args.command == "submit":
            out = cmd_submit(args, args.root)
            print(json.dumps(out))
            return 0 if out.get("ok") else 1
        if args.command == "watch":
            out = cmd_watch(args, args.root)
            print(json.dumps(out))
            return 0 if out.get("ok") else 1
        if args.command == "alerts":
            out = cmd_alerts(args, args.root)
            print(json.dumps(out))
            return 0 if out.get("ok") else 1
        if args.command == "kill":
            out = cmd_kill(args, args.root)
            print(json.dumps(out))
            return 0 if out.get("ok") else 1
        if args.command == "results":
            out = cmd_results(args, args.root)
            print(json.dumps(out))
            return 0 if out.get("ok") else 1
        if args.command == "_watch":
            watch_loop(args.root, args.run_id, _watch_config_from_args(args))
            return 0
        print(json.dumps(error_envelope(tool, "BAD_REQUEST", "unknown command: %s" % args.command)))
        return 1
    except RunnerError as e:
        print(json.dumps(error_envelope(tool, e.code, e.message, run_id=e.run_id, retryable=e.retryable)))
        return 1
    except Exception as e:
        print(json.dumps(error_envelope(tool, "INTERNAL_ERROR", str(e))))
        return 1


if __name__ == "__main__":
    sys.exit(main())
