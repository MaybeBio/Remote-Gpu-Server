"""Typer entry point: ``gpuctl [--host HOST] <command...>``."""

from __future__ import annotations

import sys
from typing import List, Optional

import typer

from . import __version__
from .config import resolve_host
from .guard import contains_privilege_command
from .ssh import run_remote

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
        "  gpuctl tmux ls"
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
    try:
        rc = run_remote(target, command or None, tty=tty)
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
