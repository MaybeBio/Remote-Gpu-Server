<div align="center">

# GPU Runner

**在远程 GPU 主机上提交、监控、解读和回收深度学习任务**

本机 CLI + 远端轻量 runner + Claude Code Skill · 纯 SSH · 纯用户态 · 禁止 root

</div>

---

## 功能

- **资源总览** — 各卡显存 / 利用率 / 温度 / 占用进程
- **任务发现** — 自动列出 tmux 会话与 GPU 进程，区分 runner 受管任务与手动任务
- **后台提交** — tmux 新会话启动，自动激活 conda 环境，立即返回 `run_id`，SSH 断开不影响训练
- **实时监控** — 轮询状态与增量日志（stdout / stderr / `metrics.jsonl`），后台 watcher 在 OOM、NaN、停滞、非零退出、磁盘过满时写入告警
- **安全护栏** — 硬性拒绝 root / `sudo` / `su` / `doas` / `pkexec`；GPU 卡锁防止并发撞卡；超时自动熔断
- **结果回收** — 查看 checkpoint / 指标，`rsync` 拉回本地
- **统一 JSON** — 所有命令输出一个 JSON 信封，便于 Agent 解析

## 快速开始

```bash
# 1. 配置 SSH 免密（默认目标 csn@pcdh，可用 --host 或 GPU_HOST 覆盖）
ssh csn@pcdh 'nvidia-smi -L'

# 2. 部署远端 runner 到 GPU 主机 ~/.local/bin/gpu-runner
gpuctl deploy

# 3. 查看 GPU 与任务
gpuctl gpus
gpuctl ps

# 4. 提交训练任务（默认 conda 环境 idr）
gpuctl submit --project myexp --cmd "python train.py" --workdir /home/csn/myexp

# 5. 监控与结果
gpuctl status --run-id <run_id>
gpuctl logs   --run-id <run_id> --metrics
gpuctl watch  --run-id <run_id>          # 后台告警
gpuctl alerts --run-id <run_id>
gpuctl results --run-id <run_id>
gpuctl pull   --run-id <run_id> --dest ./pulled/<run_id>

# 6. 停止
gpuctl kill --run-id <run_id>
```

## 命令

| 命令 | 作用 |
| --- | --- |
| `gpuctl deploy` | 部署 / 更新远端 `gpu-runner` |
| `gpuctl version` | 本地版本与配置 |
| `gpuctl gpus` | GPU 显存、利用率、占用进程 |
| `gpuctl ps` | tmux 会话与 GPU 进程（`managed` / `run_id`） |
| `gpuctl submit` | 提交后台任务（`--project --cmd --workdir [--conda-env idr] [--gpus 0,1] [--timeout 3600]`） |
| `gpuctl status` | 刷新并返回任务状态，或列出最近任务 |
| `gpuctl logs` | 增量读取日志与指标（`--offset` / `--metrics` / `--stream`） |
| `gpuctl watch` | 启动后台 watcher，异常时写入告警 |
| `gpuctl alerts` | 增量读取告警（`--after-offset`） |
| `gpuctl kill` | 停止任务并释放 GPU 锁 |
| `gpuctl results` | 列出 run 文件与最近产出、最终指标 |
| `gpuctl pull` | `rsync` 拉回 run 目录或指定远端路径 |

所有命令输出统一 JSON 信封：

```json
{"ok": true, "tool": "gpu_status", "run_id": null, "data": {}, "error": null}
{"ok": false, "tool": "gpu_submit", "run_id": null, "data": null,
 "error": {"code": "GPU_BUSY", "message": "...", "retryable": true}}
```

## 目录结构

```text
gpu_runner/gpu_runner.py    远端 runner（单文件，Python 3.8+ 标准库）
gpuctl/gpuctl               本机 CLI（单文件，SSH 透传）
skill/gpu-runner/SKILL.md   Claude Code 使用规范
tests/                      单元测试 + 可选远端集成脚本
```

远端数据目录 `~/.gpu_agent/`：

```text
runs/<run_id>/   cmd.sh · meta.json · status.json · pid · stdout.log · stderr.log · exit_code · metrics.jsonl · alerts.jsonl
locks/           每卡一个锁文件
watchers/        watcher pid 文件
```

训练脚本可通过环境变量 `$RUN_DIR` 追加写 `metrics.jsonl`（每行一个 JSON），供 `logs --metrics` 与 watcher 读取。

## 配置

| 项 | 默认值 | 覆盖方式 |
| --- | --- | --- |
| SSH 目标 | `csn@pcdh` | `--host` / `GPU_HOST` |
| 远端 runner 路径 | `~/.local/bin/gpu-runner` | `--remote-bin` |
| 远端数据根 | `~/.gpu_agent` | `--remote-root` / `GPU_RUNNER_ROOT` |
| conda 环境 | `idr` | `--conda-env` |

## 安全

- runner 检测到 `euid == 0` 直接拒绝执行；任何提交命令含 `sudo` / `su` / `doas` / `pkexec` 一律 `GUARD_DENIED`
- 工具自身不提供提权入口；需要 root 的操作请人工执行
- 手动 `tmux` / 进程（`managed: false`）的 `kill --pid` / `kill --tmux-session` 需人工确认

## 测试

```bash
python3 -m unittest discover -s tests -t . -v
```

可选的真实远端集成检查（需连接 GPU 主机，纯用户态，不触碰系统路径）：

```bash
python3 tests/integration_remote.py --host csn@pcdh
```
