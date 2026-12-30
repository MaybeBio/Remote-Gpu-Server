---
name: gpu-runner
description: 在远程 GPU 主机（csn@pcdh）执行命令、查看 GPU、管理 tmux 中的深度学习任务、循环改代码并跑测试时使用。统一通过 gpuctl 透传，禁止 root/sudo。
---

# gpuctl：远程 GPU 主机命令透传

需求：像本地一样在 GPU 主机上执行命令、读文件、看输出。统一用本机 CLI `gpuctl`（SSH 透传，GPU 主机无需部署任何东西）。

```bash
gpuctl nvidia-smi
gpuctl --host csn@pcdh wc -l /home/csn/xx.file
gpuctl ls -la /home/csn/proj
gpuctl tmux ls
```

## 基本规则

- 默认 host `csn@pcdh`，可用 `--host` / `-H` 或环境变量 `GPU_HOST` 覆盖。
- 参数原样透传到远端，普通命令不需要额外引号；`gpuctl nvidia-smi` 等价于 `ssh csn@pcdh nvidia-smi`。退出码原样返回。
- **禁止 root / sudo / su / doas / pkexec**：工具会以退出码 `126` 在本地拒绝。需要提权时停下，把确切命令交给用户。
- 默认 conda 环境 `idr`。
- 互动式命令（`tmux attach`、`less` 等）加 `-t`：`gpuctl -t tmux attach -t run1`。

## 持久 shell：`--tmux NAME`

跨命令保持 `cd` / `conda activate` / `export` 环境变量：

```bash
gpuctl --tmux work cd /mnt/sdb/zht
gpuctl --tmux work conda activate idr
gpuctl --tmux work pwd
gpuctl --tmux work              # 不带命令 = attach 进该 session（Ctrl-b d 退出）
```

- 命令参数按本地 shell 写法直接给，**不要整条加引号**；整条加引号会被当成一个带空格的可执行文件名。
- shell 语法（`source`、`$VAR`、管道 `|`、重定向 `>`、`&&`、`~`）需要远端 shell 解释时，用 `-s` 并在本地用单引号包住：
  ```bash
  gpuctl --tmux work -s 'source ~/.bashrc && echo $HOME'
  gpuctl --tmux work -s 'cd /home/csn/proj && conda activate idr && python test.py'
  ```
- 不加 `-s` 时 `~` 和 `$HOME` 会被**本机** shell 先展开成本机路径，涉及远端家目录请用 `-s '...'` 或写绝对路径 `/home/csn/...`。
- 带 `--timeout N` 可限制等待秒数（默认 `0` 一直等；超时退出码 `124`，命令继续在 session 里运行）。
- 一个 session 是串行的：长训练不要在 `--tmux work` 里前台阻塞，改用独立 session（见下）。

## 多轮 loop：改代码 → 起测试 → 读结果 → 评估 GPU

1. **读写远端文件**（gpuctl 无内置 push/pull，用 stdin 管道或 rsync/scp）：
   ```bash
   # 上传（覆盖写远端文件）
   cat local.py | gpuctl bash -c 'cat > /home/csn/proj/train.py'
   # 下载
   gpuctl cat /home/csn/proj/train.py > local.py
   # 批量同步（直接 ssh/scp/rsync，同一套免密）
   rsync -av --exclude '*.pth' ./proj/ csn@pcdh:/home/csn/proj/
   ```
   注意：`gpuctl bash -c 'cat > path'` 里的单引号由本机保留，重定向 `>` 在远端执行；`cat > /path` 也可写成 `tee /path > /dev/null`。
2. **短测试（前台、同步拿结果）**：
   ```bash
   gpuctl --tmux work -s 'cd /home/csn/proj && python test.py'
   ```
   输出和退出码直接返回。
3. **长任务（独立 tmux session，编号命名，写日志和退出码文件，不阻塞当前调用）**：
   ```bash
   gpuctl tmux new -d -s run1 'cd /home/csn/proj && source /home/csn/program/miniconda3/etc/profile.d/conda.sh && conda activate idr && python train.py > ~/run1.log 2>&1; echo $? > ~/run1.rc'
   ```
   **`tmux new -d` 立即返回、不返回任务退出码**，所以让命令把 `$?` 写入 `~/run1.rc`，agent 轮询该文件判断完成/失败。
   短任务也可在独立持久 shell 里前台跑（阻塞直到结束并返回输出/退出码）：
   ```bash
   gpuctl --tmux run1 -s 'cd /home/csn/proj && conda activate idr && python train.py > ~/run1.log 2>&1; echo $? > ~/run1.rc'
   ```
   若担心前台阻塞过久，加 `--timeout 10`：超时返回 124，任务仍在 session 里继续，之后照常轮询 `run1.log` / `run1.rc`。
4. **随时拿结果**：
   ```bash
   gpuctl tail -n 100 ~/run1.log
   gpuctl cat ~/run1.rc          # 0 = 成功；非 0 = 失败退出码
   gpuctl tmux capture-pane -p -t run1 -S -100
   gpuctl tmux ls                 # 列出 session
   gpuctl tmux kill-session -t run1
   ```
   轮询间隔 15~30 秒；单次命令不要阻塞死等；每轮循环设上限。
5. **评估 GPU**：
   ```bash
   gpuctl nvidia-smi
   gpuctl nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
   gpuctl nvidia-smi --query-gpu=index,memory.free --format=csv,noheader
   ```
   GPU 显存/利用率是整机合计，需结合 `nvidia-smi` 进程列表判断归属。

## 常用快捷命令

```bash
gpuctl --push <local> <remote>     # rsync 上传文件/目录
gpuctl --pull <remote> <local>     # rsync 下载
gpuctl --ps                        # tmux 会话/窗格 + GPU 显存/利用率/进程
gpuctl --run [--name t001] [-s] <cmd...>   # 后台任务，日志 /tmp/gpuctl/<name>.log，退出码 /tmp/gpuctl/<name>.rc
gpuctl --run --fg [-s] <cmd...>    # 后台任务并前台跟随输出直到结束（退出码=任务退出码）
gpuctl --logs <name> [--lines N] [--fg]    # 看日志 / 跟随到结束
gpuctl --status <name> | --status all      # 任务状态（running / finished rc=N）
gpuctl --wait <name> [--timeout SEC]       # 等任务结束，退出码=任务退出码；超时 124
gpuctl tmux attach -t <name> / kill-session -t <name>   # 肉眼看 / 杀任务
```

- 默认任务名自动取下一个空闲的 `tNNN`（t001、t002…），自定义用 `--name NAME`。
- 退出码 0 成功，非 0 失败；`gpuctl --wait` / `--run --fg` 直接以任务退出码退出，方便 agent 判断。
- `--logs/--status/--wait` 的 NAME 必须与 `--run` 同名。

## 判定原则

- 读完日志/rc 文件再下结论，不要仅凭进程存在判断训练正常。
- 完成 = 进程已退出且 rc 为 0；失败 = rc 非 0 或日志有异常（OOM/NaN/Traceback）。
- 长任务建议一个测试/实验一个编号 session（run1、run2…），工作态（cd/conda）留在 `work`。
- SSH 连接失败（退出码 255）不得据此判定任务已死亡，放慢重试。
