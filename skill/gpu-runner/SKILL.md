---
name: gpu-runner
description: 在远程 GPU 主机（csn@pcdh）执行命令、查看 GPU、管理 tmux 中的深度学习任务时使用。统一通过 gpuctl 透传，禁止 root/sudo。
---

# gpuctl：远程 GPU 主机命令透传

需求：像本地一样在 GPU 主机上执行命令、读文件、看输出。统一用本机 CLI `gpuctl`（SSH 透传，GPU 主机无需部署任何东西）。

```bash
gpuctl nvidia-smi
gpuctl --host csn@pcdh wc -l /home/csn/xx.file
gpuctl ls -la /home/csn/proj
gpuctl tmux ls
```

## 规则

- 默认 host `csn@pcdh`，可用 `--host` 或环境变量 `GPU_HOST` 覆盖。
- 参数原样透传到远端，不需要额外引号；`gpuctl nvidia-smi` 等价于 `ssh csn@pcdh nvidia-smi`。
- **禁止 root / sudo / su / doas / pkexec**：工具会以退出码 `126` 在本地拒绝。需要提权时停下，把确切命令交给用户。
- 长任务在远端 tmux 中运行，断开 SSH 不影响；用编号命名 session 便于重连：
  ```bash
  gpuctl tmux new -d -s run1 'source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate idr && cd /home/csn/proj && python train.py > ~/run1.log 2>&1'
  gpuctl tmux ls
  gpuctl tmux capture-pane -p -t run1 -S -100
  gpuctl tail -n 100 ~/run1.log
  gpuctl nvidia-smi
  gpuctl tmux kill-session -t run1
  ```
- 默认 conda 环境 `idr`，常用 `conda run -n idr <cmd>` 或先 `conda activate idr`。
- 交互式命令加 `-t`：`gpuctl -t tmux attach -t run1`。
- 需要跨命令保持 `cd` / `conda activate` / 环境变量时用 `--tmux NAME`（持久 bash 会话）：
  ```bash
  gpuctl --tmux work cd /mnt/sdb/zht
  gpuctl --tmux work conda activate idr
  gpuctl --tmux work pwd
  gpuctl --tmux work              # 直接 attach 进该 session
  ```
  命令参数按本地 shell 写法直接给，不要整条加引号。需要远端解释 `~`/`$VAR`/管道/重定向时用 `-s` 并在本地加单引号：`gpuctl --tmux work -s 'source ~/.bashrc && echo $HOME'`。
- 读完日志再下结论，不要仅凭进程存在判断训练正常；GPU 显存/利用率是整机合计。
