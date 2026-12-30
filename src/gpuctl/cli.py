"""Typer entry point: ``gpuctl [--host HOST] <command...>``."""

from __future__ import annotations

import sys
from typing import List, Optional

import typer

from . import __version__
from .config import resolve_host
from .guard import contains_privilege_command
from .ssh import run_remote
from .tmux import TmuxError, TmuxTimeout, attach_session, run_in_tmux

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
        "  gpuctl tmux ls\n\n"
        "Persistent shell in a remote tmux session:\n\n"
        "  gpuctl --tmux work cd /mnt/sdb/zht\n\n"
        "  gpuctl --tmux work pwd\n\n"
        "  gpuctl --tmux work"
    ),
)


def _echo_err(msg: str) -> None:
    typer.echo(msg, err=True)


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
        help="Seconds to wait in --tmux mode (0 = wait forever)",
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
