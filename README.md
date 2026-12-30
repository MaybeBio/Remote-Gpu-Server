<div align="center">

# gpuctl

**Run any command on a remote GPU host like it is local**

One local CLI · plain SSH · nothing to install on the GPU host · no root

<p>
  <a href="#installation">Install</a> |
  <a href="#usage">Usage</a> |
  <a href="#tasks">Tasks</a> |
  <a href="#skill">Skill</a> |
  <a href="README.zh-CN.md">简体中文</a>
</p>

</div>

---

## Features

- Direct passthrough: `gpuctl nvidia-smi`, `gpuctl wc -l xx.file` — no manual quoting
- Live stdout/stderr passthrough with the remote exit code; interactive commands supported (`gpuctl -t tmux attach -t run1`)
- Reuses an SSH ControlMaster connection across calls
- Local-only install; nothing to deploy on the GPU host
- Hard local block on `sudo` / `su` / `doas` / `pkexec`

## Installation

```bash
# uvx (run without installing)
uvx --from gpuctl-ssh gpuctl --version

# uv tool
uv tool install gpuctl-ssh

# pipx
pipx install gpuctl-ssh

# pip
pip install gpuctl-ssh
```

From Git or source:

```bash
pipx install git+https://github.com/MaybeBio/Remote-Gpu-Server.git
uvx --from git+https://github.com/MaybeBio/Remote-Gpu-Server.git gpuctl --version
pip install .
```

## Usage

```bash
gpuctl [--host HOST] [--tty] [--version] -- <command...>
```

| Option | Description |
| --- | --- |
| `--host`, `-H` | SSH target; default `$GPU_HOST` or `csn@pcdh` |
| `--tty`, `-t` | Force pseudo-terminal allocation (`ssh -t`) for `tmux attach`, etc. |
| `--tmux NAME`, `-T NAME` | Run in a persistent remote tmux bash session; `cd`/`export`/`conda activate` persist |
| `--timeout SEC` | Wait limit for `--tmux` (and `--run --fg` / `--logs --fg` / `--wait`), default `0` = forever; timeout exits `124`, command keeps running |
| `--shell`, `-s` | Pass remaining args as one shell string to the remote shell (`~`, `$VAR`, pipes, redirection; quote locally) |
| `--version` | Show version |

Examples:

```bash
# Run anything like it is local
gpuctl nvidia-smi
gpuctl --host csn@pcdh wc -l /home/csn/xx.file
gpuctl ls -la /home/csn/proj
gpuctl cat /home/csn/proj/train.py

# Interactive shell / remote tmux
gpuctl
gpuctl -t tmux attach -t run1

# Long jobs in remote tmux survive SSH disconnects
gpuctl tmux new -d -s run1 'conda run -n idr python train.py > ~/run1.log 2>&1'
gpuctl tmux capture-pane -p -t run1 -S -100
gpuctl tail -n 100 ~/run1.log
gpuctl tmux ls
gpuctl tmux kill-session -t run1
```

### Persistent shell: `--tmux NAME`

Without `--tmux`, every call is an independent SSH command, so `cd` does not persist. With `--tmux NAME`, commands are sent to a persistent bash inside the remote tmux session `NAME`; working directory, exported variables and activated conda env persist across calls:

```bash
gpuctl --tmux work cd /mnt/sdb/zht
gpuctl --tmux work conda activate idr
gpuctl --tmux work pwd                      # -> /mnt/sdb/zht
gpuctl --tmux work python train.py
gpuctl --tmux work                          # no command = attach to the session
```

- Type command arguments the same way as in a local shell; do not wrap the whole command in quotes (`gpuctl --tmux work ls -l`, not `"ls -l"`).
- Output is returned when the command finishes, with its exit code; use a separate tmux session for long jobs.
- `gpuctl tmux kill-session -t work` removes the session.

### Shell syntax: `--shell` / `-s`

By default args are passed as argv (so `~` and `$VAR` are expanded by the **local** shell first). To have the remote shell expand `~`, `$VAR`, pipes or redirection, use `-s` with a single locally quoted string:

```bash
gpuctl --tmux work -s 'source ~/.bashrc && echo $HOME'
gpuctl --tmux work -s 'ls ~/*.py | wc -l'
gpuctl -s 'cd /mnt/sdb/zht && pwd'
```

> Note: `gpuctl nvidia-smi --help` passes `--help` to the remote command; `gpuctl --help` is gpuctl's own help.

## Tasks

Each detached task runs in a numbered tmux session (default `t001`, `t002`, ...; override with `--name`). Full output goes to `/tmp/gpuctl/<name>.log`, the exit code to `/tmp/gpuctl/<name>.rc`:

```bash
gpuctl --run --name t001 -s 'cd /home/csn/proj && python train.py'   # start detached
gpuctl --run -s 'python test.py'                                     # auto name
gpuctl --run --fg -s 'python quick_test.py'                          # start and follow until done
gpuctl --logs t001 [--lines 100] [--fg]                              # print log / follow
gpuctl --status t001                                                 # running / finished rc=N
gpuctl --status all                                                  # list all tasks
gpuctl --wait t001 --timeout 600                                     # wait; exit code = task exit code
```

- Exit code `0` = success, non-zero = failure; `--wait` / `--fg` exit with the task's exit code; timeout exits `124` (the task keeps running).
- Attach to watch: `gpuctl -t tmux attach -t t001` (`Ctrl-b d` to detach); stop: `gpuctl tmux kill-session -t t001`.
- Detached tasks run in a non-interactive shell, so `conda` is not on PATH; initialize explicitly:
  `source /home/csn/program/miniconda3/etc/profile.d/conda.sh && conda activate idr`.

## File transfer: `--push` / `--pull`

```bash
gpuctl --push ./code.py /home/csn/proj/          # rsync upload (parent dir auto-created)
gpuctl --push ./proj/ /home/csn/proj/            # upload a directory
gpuctl --pull /home/csn/proj/run.log ./          # rsync download (parent dir auto-created)
```

## Overview: `--ps`

Lists remote tmux sessions/panes plus GPU memory/utilisation and GPU processes in one call:

```bash
gpuctl --ps
```

## Security

- Any arg token matching `sudo` / `su` / `doas` / `pkexec` (including quoted or path-qualified forms) is rejected locally with exit code `126`, without connecting
- The tool provides no privilege-escalation entry point

## Exit codes

- Normal: remote command exit code passed through
- `126`: blocked privilege command
- `127`: local `ssh` not found
- `130`: interrupted with Ctrl-C

## Skill

`skill/gpu-runner/SKILL.md` describes the recommended commands and agent workflow (loop: edit -> test -> read results -> check GPU).
