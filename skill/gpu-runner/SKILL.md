---
name: gpu-runner
description: Use when running commands, checking GPUs, or managing deep-learning tasks on the remote GPU host (csn@pcdh) with the local gpuctl CLI — SSH passthrough, persistent tmux shells, background tasks with logs and exit codes, file push/pull. Never use root/sudo.
---

# gpuctl — remote GPU host command runner

`gpuctl` is a local CLI that runs commands on the remote GPU host over SSH and
returns their output and exit code, like a local command. Nothing is deployed
on the GPU host. Default host `csn@pcdh` (override with `--host/-H` or
`$GPU_HOST`); default conda env `idr`.

```bash
gpuctl nvidia-smi
gpuctl --host csn@pcdh wc -l /home/csn/x.txt
gpuctl ls -la /home/csn/proj
```

## Hard rules

- **Never use root / `sudo` / `su` / `doas` / `pkexec`.** gpuctl rejects such
  arguments locally with exit code `126`. If root is truly needed, stop and
  hand the exact command to the user.
- Do not kill, signal, or modify tmux sessions / processes you did not start
  (e.g. existing user jobs on the shared host). Check with `gpuctl --ps` first.
- Read the log and rc file before concluding anything; a live process is not
  proof that training is healthy. GPU memory/utilisation are host-wide totals.
- SSH exit code `255` means connection failure, not task death — retry slowly.

## Argument rules

- Normal args pass through as argv (no extra quotes): `gpuctl nvidia-smi`.
- `~` and `$VAR` are expanded by the **local** shell first. For remote shell
  syntax (`source`, `$VAR`, pipes, `>`, `&&`, globs) use `-s` with one locally
  single-quoted string:
  ```bash
  gpuctl --tmux work -s 'source ~/.bashrc && echo $HOME'
  gpuctl -s 'ls ~/*.py | wc -l'
  ```
- Do NOT wrap a whole command in quotes without `-s` — it becomes one
  executable name containing spaces.
- Interactive/TUI commands need `-t`: `gpuctl -t tmux attach -t run1`.
- `gpuctl nvidia-smi --help` passes `--help` to the remote command;
  `gpuctl --help` is gpuctl's own help.

## Persistent shell — `--tmux NAME`

Commands run in a persistent interactive bash inside remote tmux session
`NAME`; `cd`, `export`, `conda activate` persist between calls.

```bash
gpuctl --tmux work cd /mnt/sdb/zht
gpuctl --tmux work conda activate idr
gpuctl --tmux work pwd
gpuctl --tmux work              # attach to the session (Ctrl-b d to detach)
```

- One session is serial: do not block `work` with a long training job.
- `--timeout N` bounds waiting (default 0 = wait; timeout exit `124`, command
  keeps running in the session).

## Background tasks — `--run`

Each task gets its own tmux session (default next free `t001`, `t002`, ...;
custom with `--name NAME`). Full output goes to `/tmp/gpuctl/<name>.log`, exit
code to `/tmp/gpuctl/<name>.rc`.

```bash
gpuctl --run -s 'python train.py'                 # detached, prints task name
gpuctl --run --name t001 --fg -s 'python test.py' # follow output until done
gpuctl --logs t001 [--lines 100] [--fg]           # print log / follow
gpuctl --status t001                              # running | finished rc=N
gpuctl --status all
gpuctl --wait t001 --timeout 600                  # exit code = task exit code
gpuctl -t tmux attach -t t001                     # watch interactively
gpuctl tmux kill-session -t t001                  # stop it (log/rc stay)
```

- `--wait` and `--run --fg` exit with the task's exit code (`124` on timeout).
- `--run` uses a non-interactive shell: **conda is not on PATH** (no
  `~/.bashrc`). Activate explicitly:
  ```bash
  gpuctl --run --name t001 -s 'source /home/csn/program/miniconda3/etc/profile.d/conda.sh && conda activate idr && cd /home/csn/proj && python train.py'
  ```
  Inside `--tmux work` (interactive bash) plain `conda activate idr` works.
- Use one task per experiment/test, and a fresh name; delete stray test
  sessions with `gpuctl tmux kill-session -t <name>`.

**Prefer `--run` over hand-built `tmux new -d` + `run1.log`/`run1.rc`**; if you
do build tmux manually, always write `$?` to an rc file yourself (`tmux new -d`
returns no exit code).

## Files — `--push` / `--pull`

```bash
gpuctl --push ./code.py /home/csn/proj/      # upload (creates remote parent dir)
gpuctl --push ./proj/ /home/csn/proj/        # upload directory
gpuctl --pull /home/csn/proj/run.log ./      # download (creates local parent dir)
```

## Inspect GPUs and running work

```bash
gpuctl --ps                       # tmux sessions/panes + GPU mem/util + GPU processes
gpuctl nvidia-smi
gpuctl nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv,noheader
gpuctl nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader
```

Check free memory with `--ps` before launching a job so it does not OOM or
disturb the user's running jobs.

## Agent loop

1. Edit locally, upload with `gpuctl --push`.
2. Quick test synchronously:
   `gpuctl --tmux work -s 'cd /home/csn/proj && conda activate idr && python test.py'`
   (output + exit code returned directly).
3. Long run in background:
   `gpuctl --run --name t001 -s 'source /home/csn/program/miniconda3/etc/profile.d/conda.sh && conda activate idr && cd /home/csn/proj && python train.py'`
4. Poll every 15–30 s with short calls, bounded (e.g. max 10 polls / 5 min):
   `gpuctl --status t001`, `gpuctl --logs t001 --lines 100`,
   `gpuctl --wait t001 --timeout 30` (exit code = 0 done / task rc / 124 still running).
5. Check GPU with `gpuctl --ps` / `nvidia-smi` queries.
6. On failure read `--logs t001` (OOM, NaN, Traceback, exit code) before
   retrying; cap automatic retries (max 5) and report evidence to the user.
