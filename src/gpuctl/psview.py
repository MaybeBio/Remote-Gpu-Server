"""Remote overview: tmux sessions/panes and GPU processes (read-only)."""

from __future__ import annotations

import subprocess
from typing import Callable

from .ssh import run_capture

GPU_CSV_FIELDS = "index,uuid,name,memory.used,memory.total,utilization.gpu"


def collect_ps(
    host: str,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict:
    """Gather tmux sessions/panes and nvidia-smi GPU/process info."""
    sessions: list[dict] = []
    res = run_capture(
        host,
        ["tmux", "list-sessions", "-F", "#{session_name}\t#{session_attached}\t#{session_windows}"],
        runner=runner,
    )
    if res.returncode == 0:
        for line in (res.stdout or "").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                sessions.append(
                    {
                        "name": parts[0],
                        "attached": parts[1] == "1",
                        "windows": parts[2],
                    }
                )

    panes: list[dict] = []
    res = run_capture(
        host,
        [
            "tmux",
            "list-panes",
            "-a",
            "-F",
            "#{session_name}\t#{window_index}.#{pane_index}\t#{pane_pid}\t#{pane_current_command}",
        ],
        runner=runner,
    )
    if res.returncode == 0:
        for line in (res.stdout or "").splitlines():
            parts = line.split("\t")
            if len(parts) >= 4:
                panes.append(
                    {
                        "session": parts[0],
                        "pane": parts[1],
                        "pid": parts[2],
                        "command": parts[3],
                    }
                )

    gpus: list[dict] = []
    res = run_capture(
        host,
        [
            "nvidia-smi",
            f"--query-gpu={GPU_CSV_FIELDS}",
            "--format=csv,noheader,nounits",
        ],
        runner=runner,
    )
    if res.returncode == 0:
        for line in (res.stdout or "").splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 6:
                gpus.append(
                    {
                        "index": cols[0],
                        "uuid": cols[1],
                        "name": cols[2],
                        "mem_used_mb": cols[3],
                        "mem_total_mb": cols[4],
                        "util_gpu_pct": cols[5],
                    }
                )

    procs: list[dict] = []
    res = run_capture(
        host,
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory,gpu_uuid",
            "--format=csv,noheader,nounits",
        ],
        runner=runner,
    )
    if res.returncode == 0:
        for line in (res.stdout or "").splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 3:
                procs.append(
                    {"pid": cols[0], "used_mem_mb": cols[1], "gpu_uuid": cols[2]}
                )

    return {"sessions": sessions, "panes": panes, "gpus": gpus, "gpu_processes": procs}


def format_ps(info: dict) -> str:
    lines: list[str] = ["tmux sessions:"]
    if info["sessions"]:
        for s in info["sessions"]:
            att = " (attached)" if s.get("attached") else ""
            lines.append(f"  {s['name']}{att} windows={s['windows']}")
    else:
        lines.append("  (none)")
    lines.append("tmux panes:")
    if info["panes"]:
        for p in info["panes"]:
            lines.append(f"  {p['session']}:{p['pane']} pid={p['pid']} cmd={p['command']}")
    else:
        lines.append("  (none)")
    lines.append("gpus:")
    if info["gpus"]:
        for g in info["gpus"]:
            lines.append(
                f"  [{g['index']}] {g['name']} mem={g['mem_used_mb']}/{g['mem_total_mb']} MiB "
                f"util={g['util_gpu_pct']}% uuid={g['uuid']}"
            )
    else:
        lines.append("  (none or nvidia-smi unavailable)")
    lines.append("gpu processes:")
    if info["gpu_processes"]:
        for p in info["gpu_processes"]:
            lines.append(
                f"  pid={p['pid']} mem={p['used_mem_mb']} MiB gpu={p['gpu_uuid']}"
            )
    else:
        lines.append("  (none)")
    return "\n".join(lines) + "\n"
