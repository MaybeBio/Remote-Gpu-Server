"""Typer entry point: ``gpuctl [--host HOST] <command...>``."""

from __future__ import annotations

import sys
from typing import List, Optional

import typer

from . import __version__
from .config import resolve_host
from .guard import contains_privilege_command
from .psview import collect_ps, format_ps
from .ssh import run_remote
from .tasks import (
    TASK_DIR,
    TaskError,
    TaskTimeout,
    follow_task,
    format_status,
    list_task_names,
    next_task_name,
    read_log,
    start_task,
    task_status,
    validate_name,
    wait_task,
)
from .tmux import TmuxError, TmuxTimeout, attach_session, run_in_tmux
from .transfer import pull as transfer_pull
from .transfer import push as transfer_push

app = typer.Typer(
    add_completion=False,
    context_settings={
        "allow_extra_args": True,
        "ignore_unknown_options": True,
        "allow_interspersed_args": False,
        "help_option_names": ["-h", "--help"],
    },
    help=(
        "Run any command on a remote GPU host over SSH, just like local.\n\n"
        "Examples:\n\n"
        "  gpuctl nvidia-smi\n\n"
        "  gpuctl --host csn@pcdh wc -l /home/csn/x.file\n\n"
        "  gpuctl --tmux work cd /mnt/sdb/zht\n\n"
        "  gpuctl --run --name t001 -s 'python train.py'   # detached task\n\n"
        "  gpuctl --logs t001 --fg                         # stream its output\n\n"
        "  gpuctl --status t001                            # running/finished/rc\n\n"
        "  gpuctl --wait t001 --timeout 600                # exit with task rc\n\n"
        "  gpuctl --ps                                     # tmux + GPU overview\n\n"
        "  gpuctl --push ./code.py /home/csn/proj/         # rsync upload\n\n"
        "  gpuctl --pull /home/csn/proj/out.log ./        # rsync download"
    ),
)


def _echo_err(msg: str) -> None:
    typer.echo(msg, err=True)


def _usage_err(msg: str) -> None:
    _echo_err(f"gpuctl: {msg}")
    raise typer.Exit(2)


@app.command(name="gpuctl")
def main(
    ctx: typer.Context,
    host: Optional[str] = typer.Option(
        None, "--host", "-H", envvar="GPU_HOST", help="SSH target, e.g. csn@pcdh"
    ),
    tty: bool = typer.Option(
        False, "--tty", "-t", help="Force pseudo-terminal allocation (-t)"
    ),
    tmux: Optional[str] = typer.Option(
        None,
        "--tmux",
        "-T",
        metavar="NAME",
        help="Run inside a persistent remote tmux bash session (cd/env/conda persist)",
    ),
    timeout: float = typer.Option(
        0.0,
        "--timeout",
        help="Seconds to wait for --tmux/--run --fg/--logs --fg/--wait (0 = forever)",
    ),
    shell: bool = typer.Option(
        False,
        "--shell",
        "-s",
        help=(
            "Pass the remaining args as one shell string to the remote shell "
            "(enables ~, $VAR, pipes, redirection; quote it locally)"
        ),
    ),
    push: bool = typer.Option(
        False, "--push", help="rsync upload: --push <local> <remote>"
    ),
    pull: bool = typer.Option(
        False, "--pull", help="rsync download: --pull <remote> <local>"
    ),
    ps: bool = typer.Option(
        False, "--ps", help="List tmux sessions/panes and GPU processes"
    ),
    run: bool = typer.Option(
        False,
        "--run",
        help=(
            "Start a detached tmux task (default name t001, t002...); "
            "log /tmp/gpuctl/<name>.log, rc /tmp/gpuctl/<name>.rc"
        ),
    ),
    name: Optional[str] = typer.Option(
        None, "--name", "-n", metavar="NAME", help="Task/session name for --run"
    ),
    fg: bool = typer.Option(
        False,
        "--fg",
        help="Follow task output until it finishes (with --run or --logs)",
    ),
    logs: Optional[str] = typer.Option(
        None, "--logs", metavar="NAME", help="Print a task's log (/tmp/gpuctl/NAME.log)"
    ),
    lines: int = typer.Option(
        0, "--lines", help="With --logs: print only the last N lines (0 = all)"
    ),
    status: Optional[str] = typer.Option(
        None,
        "--status",
        metavar="NAME",
        help="Show task state/rc (NAME, or 'all' to list tasks)",
    ),
    wait: Optional[str] = typer.Option(
        None,
        "--wait",
        metavar="NAME",
        help="Wait until task NAME finishes; exit with the task's rc",
    ),
    version: bool = typer.Option(False, "--version", help="Show version and exit"),
) -> None:
    if version:
        typer.echo(f"gpuctl {__version__}")
        raise typer.Exit(0)

    command: List[str] = list(ctx.args)

    if contains_privilege_command(command):
        _echo_err(
            "gpuctl: refusing privilege command (sudo/su/doas/pkexec); run it yourself if truly needed"
        )
        raise typer.Exit(126)

    target = resolve_host(host)

    if push or pull:
        if len(command) != 2:
            _usage_err("--push/--pull need exactly two paths: <local> <remote> or <remote> <local>")
        try:
            if push:
                res = transfer_push(target, command[0], command[1])
            else:
                res = transfer_pull(target, command[0], command[1])
        except FileNotFoundError as exc:
            _echo_err(f"gpuctl: {exc}")
            raise typer.Exit(1)
        if res.returncode != 0:
            err = (res.stderr or "").strip()
            if err:
                _echo_err(err)
            raise typer.Exit(int(res.returncode))
        raise typer.Exit(0)

    if ps:
        info = collect_ps(target)
        typer.echo(format_ps(info), nl=False)
        raise typer.Exit(0)

    if run:
        try:
            task = name or next_task_name(target)
            validate_name(task)
            start_task(target, task, command, shell=shell)
        except TaskError as exc:
            _echo_err(f"gpuctl: {exc}")
            raise typer.Exit(1)
        if fg:
            try:
                rc = follow_task(target, task, timeout=timeout)
            except TaskTimeout as exc:
                _echo_err(f"gpuctl: {exc}")
                raise typer.Exit(124)
            except TaskError as exc:
                _echo_err(f"gpuctl: {exc}")
                raise typer.Exit(1)
            raise typer.Exit(rc)
        typer.echo(
            f"started {task} (log: {TASK_DIR}/{task}.log, rc: {TASK_DIR}/{task}.rc)"
        )
        raise typer.Exit(0)

    if logs is not None:
        try:
            if fg:
                rc = follow_task(target, logs, timeout=timeout)
                raise typer.Exit(rc)
            typer.echo(read_log(target, logs, lines=lines), nl=False)
        except TaskTimeout as exc:
            _echo_err(f"gpuctl: {exc}")
            raise typer.Exit(124)
        except TaskError as exc:
            _echo_err(f"gpuctl: {exc}")
            raise typer.Exit(1)
        raise typer.Exit(0)

    if status is not None:
        try:
            if status == "all":
                names = list_task_names(target)
                if not names:
                    typer.echo("no tasks")
                for item in names:
                    typer.echo(format_status(task_status(target, item)))
            else:
                typer.echo(format_status(task_status(target, status)))
        except TaskError as exc:
            _echo_err(f"gpuctl: {exc}")
            raise typer.Exit(1)
        raise typer.Exit(0)

    if wait is not None:
        try:
            rc = wait_task(target, wait, timeout=timeout)
        except TaskTimeout as exc:
            _echo_err(f"gpuctl: {exc}")
            raise typer.Exit(124)
        except TaskError as exc:
            _echo_err(f"gpuctl: {exc}")
            raise typer.Exit(1)
        raise typer.Exit(rc)

    if tmux is not None:
        try:
            if not command:
                rc = attach_session(target, tmux)
            else:
                rc, output = run_in_tmux(
                    target, tmux, command, timeout=timeout, shell=shell
                )
                typer.echo(output, nl=False)
        except TmuxTimeout as exc:
            _echo_err(f"gpuctl: {exc}")
            raise typer.Exit(124)
        except TmuxError as exc:
            _echo_err(f"gpuctl: {exc}")
            raise typer.Exit(1)
        except FileNotFoundError:
            _echo_err("gpuctl: ssh executable not found")
            raise typer.Exit(127)
        except KeyboardInterrupt:
            raise typer.Exit(130)
        raise typer.Exit(rc)

    try:
        rc = run_remote(target, command or None, tty=tty, shell=shell)
    except FileNotFoundError:
        _echo_err("gpuctl: ssh executable not found")
        raise typer.Exit(127)
    except KeyboardInterrupt:
        raise typer.Exit(130)
    except OSError as exc:
        _echo_err(f"gpuctl: failed to run ssh: {exc}")
        raise typer.Exit(1)
    raise typer.Exit(rc)


if __name__ == "__main__":
    app()
