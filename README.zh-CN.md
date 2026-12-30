<div align="center">

# gpuctl

**像本地一样，在远程 GPU 主机上执行任意命令**

一个本机 CLI · 纯 SSH · 无需远端部署 · 禁止 root

<p>
  <a href="#特性">特性</a> |
  <a href="#安装">安装</a> |
  <a href="#用法">使用说明</a> |
  <a href="#远程任务-run--logs--status--wait">任务</a> |
  <a href="#内置skill">Skill</a> |
  <a href="README.md">English</a>
</p>

</div>

---

## 特性

- 直接透传：`gpuctl nvidia-smi`、`gpuctl wc -l xx.file`，参数不用手动加引号
- 输出实时直通，退出码原样返回；支持交互命令（`gpuctl -t tmux attach -t run1`）
- 复用 SSH ControlMaster 连接，每次调用不重新握手
- 纯本机安装，GPU 主机不需要部署任何代码
- 硬性拦截 `sudo` / `su` / `doas` / `pkexec`

## 安装

```bash
# uvx（免安装直接运行）
uvx --from gpuctl-ssh gpuctl --version

# uv tool
uv tool install gpuctl-ssh

# pipx
pipx install gpuctl-ssh

# pip
pip install gpuctl-ssh
```

从 Git 仓库或源码安装：

```bash
pipx install git+https://github.com/MaybeBio/Remote-Gpu-Server.git
uvx --from git+https://github.com/MaybeBio/Remote-Gpu-Server.git gpuctl --version
pip install .
```

## 用法

```bash
gpuctl [--host HOST] [--tty] [--version] -- <command...>
```

| 选项 | 说明 |
| --- | --- |
| `--host`, `-H` | SSH 目标，默认 `$GPU_HOST` 或 `csn@pcdh` |
| `--tty`, `-t` | 强制分配伪终端（`ssh -t`），用于 `tmux attach` 等交互命令 |
| `--tmux NAME`, `-T NAME` | 在远端持久 tmux bash 会话中执行；`cd`/`export`/`conda activate` 跨调用保留 |
| `--timeout SEC` | `--tmux`（以及 `--run --fg` / `--logs --fg` / `--wait`）等待上限，默认 `0` 一直等待；超时退出码 `124`，任务继续运行 |
| `--shell`, `-s` | 把剩余参数当作一条 shell 字符串交给远端 shell 解释（支持 `~`、`$VAR`、管道、重定向；本地记得加引号） |
| `--version` | 显示版本 |

示例：

```bash
# 像本地一样执行任意命令
gpuctl nvidia-smi
gpuctl --host csn@pcdh wc -l /home/csn/xx.file
gpuctl ls -la /home/csn/proj
gpuctl cat /home/csn/proj/train.py

# 进入交互式 shell / 远程 tmux
gpuctl
gpuctl -t tmux attach -t run1

# 长任务在远端 tmux 里跑（断开 SSH 不影响）
gpuctl tmux new -d -s run1 'conda run -n idr python train.py > ~/run1.log 2>&1'
gpuctl tmux capture-pane -p -t run1 -S -100
gpuctl tail -n 100 ~/run1.log
gpuctl tmux ls
gpuctl tmux kill-session -t run1
```

### 持久 shell：`--tmux NAME`

不带 `--tmux` 时每次调用都是独立 SSH 命令，`cd` 等状态不保留。加 `--tmux NAME` 后命令被送进远端名为 `NAME` 的 tmux 会话里的常驻 bash 执行，状态跨调用保留：

```bash
gpuctl --tmux work cd /mnt/sdb/zht
gpuctl --tmux work conda activate idr
gpuctl --tmux work pwd                      # → /mnt/sdb/zht
gpuctl --tmux work python train.py
gpuctl --tmux work                          # 不带命令 = 直接 attach 进该 session
```

- 命令按本地 shell 方式直接写参数，不要整条加引号（`gpuctl --tmux work ls -l`，不是 `gpuctl --tmux work "ls -l"`）。
- 输出在命令结束后一次性返回，退出码原样返回；长任务建议开独立的 tmux session（如 `--tmux train`）。
- `gpuctl tmux kill-session -t work` 可删除会话。

### shell 语法：`--shell` / `-s`

默认参数按 argv 原样传给远端（`~` 和 `$VAR` 会像本地一样先被**本机** shell 展开）。需要远端 shell 解释 `~`、`$VAR`、管道、重定向时，用 `-s` 并把整条命令用单引号包起来：

```bash
gpuctl --tmux work -s 'source ~/.bashrc && echo $HOME'
gpuctl --tmux work -s 'ls ~/*.py | wc -l'
gpuctl -s 'cd /mnt/sdb/zht && pwd'
```

> 注意：`gpuctl nvidia-smi --help` 会把 `--help` 透传给远端命令；`gpuctl --help` 才是本工具帮助。

## 远程任务：`--run` / `--logs` / `--status` / `--wait`

每个后台任务在远端开一个编号 tmux 会话（默认 `t001`、`t002`…，可用 `--name` 自定义），输出写入 `/tmp/gpuctl/<name>.log`，退出码写入 `/tmp/gpuctl/<name>.rc`：

```bash
gpuctl --run --name t001 -s 'cd /home/csn/proj && python train.py'   # 后台启动
gpuctl --run -s 'python test.py'                                     # 自动编号
gpuctl --run --fg -s 'python quick_test.py'                          # 前台跟输出直到结束
gpuctl --logs t001 [--lines 100] [--fg]                              # 查看日志 / 持续跟踪
gpuctl --status t001                                                 # running / finished rc=N
gpuctl --status all                                                  # 列出所有任务
gpuctl --wait t001 --timeout 600                                     # 等到结束，退出码=任务退出码
```

- 退出码 `0` 成功、非 0 失败；`--wait`/`--fg` 会以任务的退出码退出；超时退出码 `124`（任务继续运行）。
- 任务也可随时用 `gpuctl -t tmux attach -t t001` 肉眼围观（`Ctrl-b d` 退出），或 `gpuctl tmux kill-session -t t001` 结束。
- 后台任务在非交互 shell 中运行，`conda` 不在 PATH；需显式初始化：`source /home/csn/program/miniconda3/etc/profile.d/conda.sh && conda activate idr`。

## 文件传输：`--push` / `--pull`

```bash
gpuctl --push ./code.py /home/csn/proj/          # rsync 上传（自动创建远端父目录）
gpuctl --push ./proj/ /home/csn/proj/            # 上传目录
gpuctl --pull /home/csn/proj/run.log ./          # rsync 下载（自动创建本地父目录）
```

## 总览：`--ps`

一次列出远端 tmux 会话/窗格以及 GPU 显存/利用率/占用进程：

```bash
gpuctl --ps
```

## 安全

- 参数中任何 token 命中 `sudo` / `su` / `doas` / `pkexec`（含引号内、带路径形式）时，命令在本地被拒绝，退出码 `126`，不会连接远端
- 工具自身不提供任何提权入口

## 退出码

- 正常：远端命令的退出码原样返回
- `126`：命中提权拦截
- `127`：本地找不到 `ssh`
- `130`：被 Ctrl-C 中断

## 内置Skill

常用命令说明与调用/接收规范见 `skill/gpu-runner/SKILL.md`，供 agent 使用。
