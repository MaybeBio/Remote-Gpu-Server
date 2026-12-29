---
name: gpu-runner
description: 在远程 GPU 主机（csn@pcdh）提交、监控、解读、停止深度学习任务时使用。禁止裸 ssh 执行训练命令，禁止任何 root/sudo 操作。
---

# gpu-runner：远程 GPU 任务操作规范

所有远程 GPU 操作（查看 GPU、提交/监控/停止训练、取回结果）统一通过本地 CLI `gpuctl` 完成，它在本地经 SSH 调用 GPU 主机上的 `gpu-runner`。**禁止裸 `ssh csn@pcdh "python ..."` 执行训练命令**。允许直接 `rsync` 将本地代码/数据同步到远端 workdir（显式源/目标，排除 checkpoint/数据集等大目录，固定 commit/hash）；其余远端状态读写一律走 `gpuctl`。

## 调用入口

- 已安装：`~/.local/bin/gpuctl`（指向本仓库 `gpuctl/gpuctl` 的符号链接；如不存在，可执行 `ln -sfn /data2/Remote-Gpu-Server/gpuctl/gpuctl ~/.local/bin/gpuctl`）。
- 本仓库回退：`/data2/Remote-Gpu-Server/gpuctl/gpuctl`（未安装或不在 PATH 时用 `./gpuctl/gpuctl <subcommand>`，参数与 `gpuctl` 完全相同）。
- 远端 runner：`gpu_runner/gpu_runner.py`，经 `gpuctl deploy` 部署到远端 `~/.local/bin/gpu-runner`；远端数据根 `~/.gpu_agent`。
- 默认 SSH 目标 `csn@pcdh`，默认 conda 环境 `idr`；可用全局参数 `--host`、`--remote-bin`、`--remote-root` 覆盖（`--host` 也可由环境变量 `GPU_HOST` 提供）。

所有命令统一输出一个 JSON 信封到 stdout：

```json
{"ok": true, "tool": "gpu_submit", "run_id": "...", "data": {...}, "error": null}
{"ok": false, "tool": "...", "run_id": null, "data": null,
 "error": {"code": "SSH_UNREACHABLE", "message": "...", "retryable": true}}
```

先看 `ok`：`ok: false` 时读 `error.code`（如 `SSH_UNREACHABLE`、`REMOTE_NOT_INSTALLED`、`GPU_BUSY`、`NOT_FOUND`、`GUARD_DENIED`）和 `error.retryable`，不要假定命令成功。`gpuctl` 退出码在 `ok: true` 时为 0，否则非 0。

## 首次使用 / 维护命令

```bash
gpuctl deploy [--source <gpu_runner.py 路径>]   # 把 gpu_runner.py 部署到远端 ~/.local/bin/gpu-runner，远端 chmod +x 后执行 version 校验
gpuctl version                                  # 本地版本与配置（不连远端）
```

若 `gpuctl` 返回 `REMOTE_NOT_INSTALLED`，先运行 `gpuctl deploy` 再继续；`gpuctl deploy` 返回 `ok: true` 后可运行 `gpuctl gpus` 确认远端 runner 可用。若 `SSH_UNREACHABLE`，放慢重试（不要高频重试），**不得据此判定任务已死亡**。

## 标准流程

1. 提交前先看资源与现状：

   ```bash
   gpuctl gpus                  # 各卡显存/利用率/进程
   gpuctl ps                    # tmux sessions/panes 与 GPU 进程（含 managed 标记）
   ```

2. 提交任务（提交前用 `rsync` 将本地代码显式同步到远端 workdir：明确源/目标，排除 checkpoint、数据集等大目录，并固定 commit/hash）：

   ```bash
   gpuctl submit --project <p> --cmd "<cmd>" --workdir <远端绝对目录> --conda-env idr
   ```

   可选：`--gpus 0,1`（指定卡）或 `--count 2 --min-free-mb 8192`（按显存自动选卡，默认 count=1、min-free-mb=4096）、`--timeout 3600`（秒，默认 3600）。
   返回 `data` 含 `run_id`、`tmux_session`、`gpu_ids`、`run_dir`（`pid` 在 tmux 启动前可能为 `null`），立即返回、不阻塞等待训练结束。
   训练脚本可通过环境变量 `$RUN_DIR` 追加写 `metrics.jsonl`（每行一个 JSON），供 `logs --metrics` / `watch` / `alerts` 读取。

3. 监控（用短命令轮询，**间隔 15~30 秒，单次调用不阻塞，每个循环设上限**，默认最多 10 次或 5 分钟，到上限后汇报进度并请求用户指示）：

   ```bash
   gpuctl status --run-id <id>              # 刷新并返回状态；也可 gpuctl status [--limit 20] 列出最近任务
   gpuctl logs --run-id <id>                # 默认 stdout 末尾 100 行
   gpuctl logs --run-id <id> --stream stderr
   gpuctl logs --run-id <id> --offset <N>   # 增量读取，下次传回 data.offset
   gpuctl logs --run-id <id> --metrics      # 解析 metrics.jsonl
   gpuctl alerts --run-id <id>              # 读取 watcher 产生的告警
   gpuctl alerts --run-id <id> --after-offset <M>  # 增量，下次传回 data.offset
   ```

   可用后台 watcher 辅助（`gpu-runner watch` 独立进程，每 30s 采样写 `alerts.jsonl`，有 `--max-seconds` 上限）：

   ```bash
   gpuctl watch --run-id <id> [--interval 30] [--stall-sec 600] [--max-seconds 7200] [--disk-warn-pct 90]
   ```

   状态机：`running` → `succeeded` / `failed` / `killed` / `timeout`。`status` 的 `data.status` 含 `state`、`reason`、`exit_code`、`ended_at` 等；`logs` 的 `data` 含 `lines`、`offset`、`metrics`。

4. 收集结果：

   ```bash
   gpuctl results --run-id <id> [--since <epoch>] [--limit 50]
   ```

   返回 `status`、`meta`、`run_files`、`workdir`、`workdir_recent`、`last_metric`。

5. 取回本地（`--dest` 必须显式给出本地目录，不会默认创建/覆盖）：

   ```bash
   gpuctl pull --run-id <id> --dest <显式本地目录>
   ```

   只拉取远端 run 目录（日志、metrics、status 等）。如需拉取 workdir 中的 checkpoint 等，用 `--remote-path <远端绝对路径>` 显式指定。

## 硬性护栏

- **禁止裸 `ssh csn@pcdh "python ..."`**（以及任何绕过 `gpuctl` 直接 ssh 执行训练/评测/改动远端状态的做法）。
- **禁止 root/sudo/su/doas/pkexec**：任何需要 root 权限的操作，**立即停下**，把确切命令原文交给用户，由用户自行决定执行方式；工具本身也会以 `GUARD_DENIED` 拒绝提权命令（包括 `submit --cmd` 中的 `sudo` 等）。
- **`kill` 用户手动任务前必须询问用户**：`gpuctl ps` 返回的 `gpu_processes[]` 每项含 `managed` 与 `run_id`。`managed: true` 且带 `run_id` 表示该进程属于某个 gpu-runner 任务（可对应到该 run，用 `gpuctl kill --run-id <id>` 停止）；`managed: false` / `run_id: null` 表示为手动或未知归属任务，对这类进程执行 `kill --pid` / `kill --tmux-session` 之前必须向用户确认，得到明确同意后才执行。本工具提交的任务一律用 `gpuctl kill --run-id <id>` 停止（可加 `--grace <秒>`，默认 5，SIGTERM 后宽限再 SIGKILL）。

  ```bash
  gpuctl kill --run-id <id> [--grace 5]
  gpuctl kill --tmux-session <name>      # 仅用户确认后
  gpuctl kill --pid <pid>                # 仅用户确认后
  ```

- **先证据后结论**：收到告警或终态后，先读 `logs` / `results` / `alerts` 给出证据（进程、日志片段、显存、checkpoint/metrics 时间戳），再做判断；不要凭猜测重跑。
- **单轮自动迭代最多 5 次**：每次修改（如改 batch size、修 bug、重试）后最多自动尝试 5 轮；达到上限或需要改变实验目标/配置假设时停下向用户汇报并请求指示。
- 遇 OOM/NaN/收敛问题先分析再重跑；连接错误重试要退避放慢。不要在命令里用阻塞死循环等待训练结束。

## 解读规则：症状 → 证据 → 参考文档

参考文档位于本仓库 `refers/remote-gpu-trainer/references/`（只读参考，不要修改或复制到别处）：

| 症状 | 先看的证据 | 参考文档 |
| --- | --- | --- |
| OOM | `logs --stream stderr` / `alerts` 中的 `oom`（`CUDA out of memory`）、`exit_code` | `refers/remote-gpu-trainer/references/training/oom-memory.md` |
| NaN/Inf | `logs --metrics` 中的非有限值、`alerts` 的 `non_finite`、loss 尖峰 | `refers/remote-gpu-trainer/references/training/precision-stability.md` |
| loss 不降 / 全零 | `logs --metrics` 曲线、stdout 日志 | `refers/remote-gpu-trainer/references/training/convergence-debugging.md` |
| GPU 空闲 / 慢 | `gpus` 利用率、日志与 checkpoint 更新节奏 | `refers/remote-gpu-trainer/references/training/throughput-profiling.md` |
| 停滞（进程存活但无输出） | `status` 中 `running` 但日志/指标无更新；`alerts` 的 `stalled` | `refers/remote-gpu-trainer/references/run-remote/monitoring_patterns.md` |
| 续训异常 | checkpoint 时间戳、`results`、`meta.json` 与日志 | `refers/remote-gpu-trainer/references/training/checkpoint-resume.md` |

常见告警类型（`gpuctl alerts` 的 `alerts[].type`）：`finished`、`exit_nonzero`、`stalled`、`oom`、`traceback`、`non_finite`、`disk_high`。告警只描述采样时刻的观察，仍需结合 `status`（终态以 `status` 为准）和日志综合判断。

判定原则（来自 `monitoring_patterns.md`）：

- 日志里出现过某字符串不等于当前状态；以进程存活/退出码与最新日志为准。
- 完成 = 进程已退出且 exit_code 为 0 或状态为 `succeeded`；失败 = `failed` / 非零 exit_code。
- 停滞 = 进程仍在但日志 mtime 超过阈值（`--stall-sec`）。
- GPU 显存/利用率是共享主机上所有任务的合计，需配合 `ps` 的进程列表判断归属。
- 每条结论都必须附带证据（文件/行内容、字段值），证据不足时明确说明并继续收集。
