<div align="center">

# gpuctl

**像本地一样，在远程 GPU 主机上执行任意命令**

一个本机 CLI · 纯 SSH · 无需远端部署 · 禁止 root

</div>

---

## 特性

- 直接透传：`gpuctl nvidia-smi`、`gpuctl wc -l xx.file`，参数不用手动加引号
- 输出实时直通，退出码原样返回；支持交互命令（`gpuctl tmux attach -t run1`）
- 复用 SSH ControlMaster 连接，每次调用不重新握手
- 纯本机安装，GPU 主机不需要部署任何代码
- 硬性拦截 `sudo` / `su` / `doas` / `pkexec`

## 安装

```bash
# pipx（推荐）
pipx install .

# 或 uv
uv tool install .

# 或 pip
pip install .
```

从 Git 仓库安装：

```bash
pipx install git+https://github.com/<you>/<repo>.git
uvx --from git+https://github.com/<you>/<repo>.git gpuctl --version
```

## 用法

```bash
gpuctl [--host HOST] [--tty] [--version] -- <command...>
```

| 选项 | 说明 |
| --- | --- |
| `--host`, `-H` | SSH 目标，默认 `$GPU_HOST` 或 `csn@pcdh` |
| `--tty`, `-t` | 强制分配伪终端（`ssh -t`），用于 `tmux attach` 等交互命令 |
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

> 注意：`gpuctl nvidia-smi --help` 会把 `--help` 透传给远端命令；`gpuctl --help` 才是本工具帮助。

## 安全

- 参数中任何 token 命中 `sudo` / `su` / `doas` / `pkexec`（含引号内、带路径形式）时，命令在本地被拒绝，退出码 `126`，不会连接远端
- 工具自身不提供任何提权入口

## 退出码

- 正常：远端命令的退出码原样返回
- `126`：命中提权拦截
- `127`：本地找不到 `ssh`
- `130`：被 Ctrl-C 中断

## 开发

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -t . -v
```

```text
pyproject.toml
src/gpuctl/
  __init__.py   版本
  cli.py        Typer 入口
  ssh.py        ssh 命令构造与执行
  guard.py      sudo 类命令拦截
  config.py     host 默认值与环境变量
tests/
skill/gpu-runner/SKILL.md   Claude Code 使用规范
```
