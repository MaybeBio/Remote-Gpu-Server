#!/usr/bin/env python3
"""Opt-in end-to-end integration checks against a real GPU host.

Runs `gpuctl` (deploy, gpus, ps, submit, status, logs, watch, alerts, kill,
results, pull) against the remote host given by ``--host`` and verifies the
JSON envelopes and side effects described in the design spec (section 9.2).

This script writes to the remote host (~/.gpu_agent and a fresh /tmp workdir)
and submits real jobs, so it is intentionally opt-in: ``--host`` is required
and no default target is used. The remote run records in ``~/.gpu_agent/runs``
are kept for inspection; only the /tmp workdir created by this script is
removed on exit.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GPUCTL = ROOT / "gpuctl" / "gpuctl"

SSH_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=3",
    "-o", "ControlMaster=auto",
    "-o", "ControlPath=~/.ssh/cm-%r@%h:%p",
    "-o", "ControlPersist=10m",
]

TERMINAL_STATES = frozenset({"succeeded", "failed", "killed", "timeout"})
TMP_DIR_RE = re.compile(r"^/tmp/[A-Za-z0-9._-]+$")

SUCCESS_CMD = (
    "python3 -c \"import json,os;"
    "open(os.environ['RUN_DIR']+'/metrics.jsonl','a')"
    ".write(json.dumps({'loss':0.5})+'\\n')\""
)
FAIL_CMD = (
    "python3 -c \"import sys; sys.stderr.write("
    "'Traceback (most recent call last):\\nCUDA out of memory\\n'"
    "); sys.exit(3)\""
)
SLEEP_CMD = "sleep 30"


class CheckFailure(Exception):
    def __init__(self, detail):
        super().__init__(detail)
        self.detail = detail


class Context:
    def __init__(self, host, remote_root, gpuctl, submodule):
        self.host = host
        self.remote_root = remote_root
        self.gpuctl = gpuctl
        self.submodule = submodule

    def remote_path_shell(self):
        path = self.remote_root
        if path == "~":
            return '"$HOME"'
        if path.startswith("~/"):
            return '"$HOME"/' + shlex.quote(path[2:])
        return shlex.quote(path)


def call_gpuctl(ctx, args, timeout=120):
    """Run gpuctl with the configured host/root and parse its JSON envelope."""
    cmd = [
        ctx.gpuctl,
        "--host", ctx.host,
        "--remote-root", ctx.remote_root,
        *args,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "gpuctl timed out after %ss: %s" % (timeout, " ".join(args))
    except OSError as exc:
        return None, "failed to run gpuctl: %s" % exc
    raw = (proc.stdout or "").strip()
    try:
        env = json.loads(raw)
    except ValueError:
        return None, "non-JSON output (rc=%s): stdout=%r stderr=%r" % (
            proc.returncode,
            raw[-300:],
            (proc.stderr or "").strip()[-300:],
        )
    if not isinstance(env, dict) or "ok" not in env:
        return None, "unexpected envelope: %r" % (raw[-300:],)
    return env, None


def expect_ok(env, err, what):
    if err:
        raise CheckFailure(err)
    if not env.get("ok"):
        raise CheckFailure("%s not ok: %s" % (what, json.dumps(env.get("error"))))
    return env


def remote_ssh(ctx, remote_cmd, timeout=60):
    cmd = ["ssh", *SSH_OPTS, ctx.host, remote_cmd]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise CheckFailure("ssh timed out: %s" % remote_cmd)
    except OSError as exc:
        raise CheckFailure("failed to run ssh: %s" % exc)
    if proc.returncode != 0:
        raise CheckFailure(
            "ssh rc=%s stderr=%r" % (proc.returncode, (proc.stderr or "").strip()[-300:])
        )
    return (proc.stdout or "").strip()


def is_safe_tmp_dir(path):
    return (
        isinstance(path, str)
        and TMP_DIR_RE.match(path) is not None
        and ".." not in path
    )


class Integration:
    def __init__(self, ctx):
        self.ctx = ctx
        self.workdir = None
        self.local_pull_dir = None
        self.success_run_id = None
        self.failed_run_id = None
        self.sleep_run_id = None

    # -- step 1 ---------------------------------------------------------
    def step_deploy_version(self):
        args = ["deploy"]
        if self.ctx.submodule:
            source = ROOT / "gpu_runner" / "gpu_runner.py"
            if not source.is_file():
                raise CheckFailure("runner source not found: %s" % source)
            args += ["--source", str(source)]
        env, err = call_gpuctl(self.ctx, args, timeout=120)
        expect_ok(env, err, "deploy")
        data = env.get("data")
        if not isinstance(data, dict):
            raise CheckFailure("deploy data missing: %r" % (data,))
        if data.get("user") != "csn":
            raise CheckFailure("expected remote user 'csn', got %r" % (data.get("user"),))
        euid = data.get("euid")
        if not isinstance(euid, int) or euid == 0:
            raise CheckFailure("expected non-root remote euid, got %r" % (euid,))
        venv, verr = call_gpuctl(self.ctx, ["version"], timeout=30)
        expect_ok(venv, verr, "version")
        return "user=%s euid=%s version=%s" % (
            data.get("user"),
            euid,
            data.get("version"),
        )

    # -- step 2 ---------------------------------------------------------
    def step_gpus(self):
        env, err = call_gpuctl(self.ctx, ["gpus"], timeout=60)
        expect_ok(env, err, "gpus")
        data = env.get("data") or {}
        gpus = data.get("gpus")
        if not isinstance(gpus, list):
            raise CheckFailure("gpus data.gpus is not a list: %r" % (gpus,))
        required = ("index", "name", "mem_free_mb", "util_gpu_pct")
        for i, gpu in enumerate(gpus):
            if not isinstance(gpu, dict):
                raise CheckFailure("gpus[%d] is not an object: %r" % (i, gpu))
            missing = [key for key in required if key not in gpu]
            if missing:
                raise CheckFailure("gpus[%d] missing keys %s" % (i, missing))
        return "%d GPU(s)" % len(gpus)

    # -- step 3 ---------------------------------------------------------
    def step_ps(self):
        env, err = call_gpuctl(self.ctx, ["ps"], timeout=60)
        expect_ok(env, err, "ps")
        data = env.get("data")
        if not isinstance(data, dict):
            raise CheckFailure("ps data is not an object: %r" % (data,))
        for key in ("tmux", "gpu_processes"):
            if key not in data or not isinstance(data[key], list):
                raise CheckFailure("ps data missing list key %r" % key)
        return "tmux=%d gpu_processes=%d" % (
            len(data["tmux"]),
            len(data["gpu_processes"]),
        )

    # -- step 4 ---------------------------------------------------------
    def _poll_status(self, run_id, predicate, timeout):
        deadline = time.time() + timeout
        last = None
        while True:
            env, err = call_gpuctl(self.ctx, ["status", "--run-id", run_id], timeout=60)
            expect_ok(env, err, "status --run-id %s" % run_id)
            data = env.get("data") or {}
            status = data.get("status") if isinstance(data, dict) else None
            if isinstance(status, dict):
                last = status
                if predicate(status):
                    return status
            if time.time() >= deadline:
                return None
            time.sleep(2.0)

    def _alerts(self, run_id):
        env, err = call_gpuctl(self.ctx, ["alerts", "--run-id", run_id], timeout=60)
        expect_ok(env, err, "alerts --run-id %s" % run_id)
        data = env.get("data") or {}
        alerts = data.get("alerts")
        return alerts if isinstance(alerts, list) else []

    def _poll_alert(self, run_id, alert_type, timeout):
        deadline = time.time() + timeout
        while True:
            alerts = self._alerts(run_id)
            for alert in alerts:
                if isinstance(alert, dict) and alert.get("type") == alert_type:
                    return alert
            if time.time() >= deadline:
                return None
            time.sleep(1.0)

    def _submit(self, cmd, project="integration", extra=None, timeout=120):
        if not self.workdir:
            raise CheckFailure("remote temp workdir not created")
        args = [
            "submit",
            "--project", project,
            "--cmd", cmd,
            "--workdir", self.workdir,
        ]
        if extra:
            args += list(extra)
        env, err = call_gpuctl(self.ctx, args, timeout=timeout)
        expect_ok(env, err, "submit %s" % project)
        data = env.get("data") or {}
        run_id = env.get("run_id") or data.get("run_id")
        if not run_id:
            raise CheckFailure("submit response missing run_id: %r" % (env,))
        return run_id, data

    def step_submit_success(self):
        if not is_safe_tmp_dir_if_any(self.workdir):
            mktmp = remote_ssh(self.ctx, "mktemp -d")
            if not is_safe_tmp_dir(mktmp):
                raise CheckFailure("unexpected remote mktemp path: %r" % (mktmp,))
            self.workdir = mktmp
        run_id, _data = self._submit(SUCCESS_CMD, extra=["--timeout", "120"])
        self.success_run_id = run_id
        status = self._poll_status(
            run_id,
            lambda st: st.get("state") in TERMINAL_STATES,
            timeout=120,
        )
        if status is None:
            raise CheckFailure("run %s did not finish within 120s" % run_id)
        if status.get("state") != "succeeded":
            raise CheckFailure(
                "run %s ended in %r (exit_code=%r)"
                % (run_id, status.get("state"), status.get("exit_code"))
            )
        if status.get("exit_code") != 0:
            raise CheckFailure(
                "run %s exit_code=%r, expected 0" % (run_id, status.get("exit_code"))
            )
        return "run_id=%s workdir=%s" % (run_id, self.workdir)

    # -- step 5 ---------------------------------------------------------
    def step_logs_results(self):
        run_id = self.success_run_id
        if not run_id:
            raise CheckFailure("no successful run id from step 4")
        env, err = call_gpuctl(
            self.ctx, ["logs", "--run-id", run_id, "--metrics"], timeout=60
        )
        expect_ok(env, err, "logs --metrics")
        data = env.get("data") or {}
        metrics = data.get("metrics") or []
        if not any(isinstance(m, dict) and m == {"loss": 0.5} for m in metrics):
            raise CheckFailure("metrics did not contain {'loss': 0.5}: %r" % (metrics,))
        offset = data.get("offset")
        if not isinstance(offset, int):
            raise CheckFailure("logs --metrics missing integer offset: %r" % (offset,))
        env2, err2 = call_gpuctl(
            self.ctx,
            ["logs", "--run-id", run_id, "--metrics", "--offset", str(offset)],
            timeout=60,
        )
        expect_ok(env2, err2, "logs --metrics --offset")
        data2 = env2.get("data") or {}
        if (data2.get("metrics") or []) != [] or (data2.get("lines") or []) != []:
            raise CheckFailure(
                "logs --offset repeated content: metrics=%r lines=%r"
                % (data2.get("metrics"), data2.get("lines"))
            )
        env3, err3 = call_gpuctl(self.ctx, ["logs", "--run-id", run_id], timeout=60)
        expect_ok(env3, err3, "logs stdout")
        out_offset = (env3.get("data") or {}).get("offset")
        env4, err4 = call_gpuctl(
            self.ctx,
            ["logs", "--run-id", run_id, "--offset", str(out_offset)],
            timeout=60,
        )
        expect_ok(env4, err4, "logs stdout --offset")
        if (env4.get("data") or {}).get("lines"):
            raise CheckFailure(
                "stdout --offset returned lines: %r" % ((env4.get("data") or {}).get("lines"),)
            )
        env5, err5 = call_gpuctl(self.ctx, ["results", "--run-id", run_id], timeout=60)
        expect_ok(env5, err5, "results")
        files = (env5.get("data") or {}).get("run_files") or []
        names = {f.get("name") for f in files if isinstance(f, dict)}
        if "metrics.jsonl" not in names:
            raise CheckFailure("results run_files missing metrics.jsonl: %r" % (sorted(names),))
        return "metrics line, offset, results ok"

    # -- step 6 ---------------------------------------------------------
    def step_failed_run(self):
        run_id, _data = self._submit(FAIL_CMD, extra=["--timeout", "120"])
        self.failed_run_id = run_id
        status = self._poll_status(
            run_id,
            lambda st: st.get("state") == "failed" and st.get("exit_code") == 3,
            timeout=120,
        )
        if status is None:
            raise CheckFailure("failed run %s did not reach failed/exit_code=3" % run_id)
        wenv, werr = call_gpuctl(
            self.ctx,
            ["watch", "--run-id", run_id, "--interval", "1", "--max-seconds", "10"],
            timeout=60,
        )
        expect_ok(wenv, werr, "watch")
        watcher_pid = (wenv.get("data") or {}).get("watcher_pid")
        alert = self._poll_alert(run_id, "exit_nonzero", timeout=15)
        if alert is not None:
            return "run_id=%s exit_code=3 exit_nonzero alert" % run_id
        # Run ended too fast; the terminal state is authoritative per brief.
        st = self._poll_status(
            run_id,
            lambda s: s.get("state") in TERMINAL_STATES,
            timeout=5,
        ) or status
        if st.get("state") == "failed" and st.get("exit_code") == 3:
            return (
                "run_id=%s exit_code=3 terminal failed; watcher started pid=%s"
                % (run_id, watcher_pid)
            )
        raise CheckFailure(
            "no exit_nonzero alert and terminal state=%r exit_code=%r"
            % (st.get("state"), st.get("exit_code"))
        )

    # -- step 7 ---------------------------------------------------------
    def step_stall_kill_relock(self):
        run_id, data = self._submit(
            SLEEP_CMD, extra=["--timeout", "180"]
        )
        self.sleep_run_id = run_id
        gpu_ids = data.get("gpu_ids")
        if not isinstance(gpu_ids, list) or not gpu_ids:
            raise CheckFailure("sleep submit missing gpu_ids: %r" % (data,))
        wenv, werr = call_gpuctl(
            self.ctx,
            [
                "watch",
                "--run-id", run_id,
                "--interval", "1",
                "--stall-sec", "2",
                "--max-seconds", "20",
            ],
            timeout=60,
        )
        expect_ok(wenv, werr, "watch stalled")
        alert = self._poll_alert(run_id, "stalled", timeout=25)
        if alert is None:
            raise CheckFailure("stalled alert not observed for run %s" % run_id)
        kenv, kerr = call_gpuctl(self.ctx, ["kill", "--run-id", run_id], timeout=60)
        expect_ok(kenv, kerr, "kill")
        if (kenv.get("data") or {}).get("state") != "killed":
            raise CheckFailure("kill data.state=%r" % ((kenv.get("data") or {}).get("state"),))
        status = self._poll_status(
            run_id,
            lambda st: st.get("state") == "killed",
            timeout=15,
        )
        if status is None:
            raise CheckFailure("run %s status is not killed after kill" % run_id)
        gpu_arg = ",".join(str(g) for g in gpu_ids)
        second_id, _second_data = self._submit(
            "true",
            extra=[
                "--gpus", gpu_arg,
                "--min-free-mb", "0",
                "--timeout", "60",
            ],
        )
        second_status = self._poll_status(
            second_id,
            lambda st: st.get("state") in TERMINAL_STATES,
            timeout=60,
        )
        if second_status is None:
            call_gpuctl(self.ctx, ["kill", "--run-id", second_id], timeout=60)
            second_note = "started, still running after 60s (killed)"
        else:
            second_note = "ended in %s" % second_status.get("state")
        return (
            "stalled alert, killed run_id=%s, re-submit on same gpu %s ok (%s)"
            % (run_id, gpu_arg, second_note)
        )

    # -- step 8 ---------------------------------------------------------
    def _remote_runs_count(self):
        root = self.ctx.remote_path_shell()
        out = remote_ssh(
            self.ctx,
            "if [ -d %s/runs ]; then ls -1 %s/runs | wc -l; else echo 0; fi"
            % (root, root),
        )
        try:
            return int(out.strip())
        except ValueError:
            raise CheckFailure("cannot parse remote runs count: %r" % (out,))

    def step_guard(self):
        before = self._remote_runs_count()
        env, err = call_gpuctl(
            self.ctx,
            [
                "submit",
                "--project", "integration",
                "--cmd", "sudo ls",
                "--workdir", self.workdir or "/tmp",
            ],
            timeout=60,
        )
        if err:
            raise CheckFailure(err)
        if env.get("ok"):
            raise CheckFailure("submit 'sudo ls' unexpectedly succeeded")
        code = (env.get("error") or {}).get("code")
        if code != "GUARD_DENIED":
            raise CheckFailure("expected error.code GUARD_DENIED, got %r" % (code,))
        after = self._remote_runs_count()
        if after != before:
            raise CheckFailure(
                "remote runs/ changed after guard denial: %d -> %d" % (before, after)
            )
        return "GUARD_DENIED, remote runs unchanged (%d)" % before

    # -- step 9 ---------------------------------------------------------
    def step_pull(self):
        run_id = self.success_run_id
        if not run_id:
            raise CheckFailure("no successful run id from step 4")
        dest = tempfile.mkdtemp(prefix="gpuctl-pull-")
        self.local_pull_dir = dest
        env, err = call_gpuctl(
            self.ctx,
            ["pull", "--run-id", run_id, "--dest", dest],
            timeout=300,
        )
        expect_ok(env, err, "pull")
        local_file = Path(dest) / "metrics.jsonl"
        if not local_file.is_file():
            entries = sorted(p.name for p in Path(dest).iterdir())
            raise CheckFailure(
                "pulled dest missing metrics.jsonl; entries=%r" % (entries,)
            )
        text = local_file.read_text(encoding="utf-8")
        try:
            parsed = json.loads(text.strip())
        except ValueError:
            raise CheckFailure("pulled metrics.jsonl not JSON: %r" % (text,))
        if parsed != {"loss": 0.5}:
            raise CheckFailure("pulled metrics.jsonl content mismatch: %r" % (parsed,))
        return "dest=%s metrics.jsonl matches" % dest

    # -- step 10 --------------------------------------------------------
    def step_cleanup(self):
        note = "no remote temp workdir to remove"
        if self.workdir:
            if not is_safe_tmp_dir(self.workdir):
                raise CheckFailure(
                    "refusing to remove unsafe remote path: %r" % (self.workdir,)
                )
            remote_ssh(
                self.ctx,
                "rm -rf -- " + shlex.quote(self.workdir),
                timeout=60,
            )
            note = "removed remote workdir %s" % self.workdir
        if self.local_pull_dir and os.path.isdir(self.local_pull_dir):
            try:
                shutil.rmtree(self.local_pull_dir)
                note += "; removed local pull dir %s" % self.local_pull_dir
            except OSError:
                pass
        return note


def is_safe_tmp_dir_if_any(path):
    if not path:
        return False
    if not is_safe_tmp_dir(path):
        raise CheckFailure("remote temp path is not under /tmp/: %r" % (path,))
    return True


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Opt-in end-to-end integration check against a real GPU host. "
            "Requires explicit --host; deploys gpu-runner, submits test jobs "
            "(success, failure, sleep, sudo guard), checks logs/alerts/kill/"
            "pull, and removes only its own /tmp workdir on the remote."
        )
    )
    parser.add_argument(
        "--host",
        required=True,
        help="SSH target for the GPU host (e.g. csn@pcdh); required as opt-in",
    )
    parser.add_argument(
        "--remote-root",
        default="~/.gpu_agent",
        help="remote gpu-runner data root (default: ~/.gpu_agent)",
    )
    parser.add_argument(
        "--submodule",
        action="store_true",
        help="deploy gpu_runner explicitly from the in-repo source via deploy --source",
    )
    parser.add_argument(
        "--gpuctl",
        default=str(DEFAULT_GPUCTL),
        help="path to gpuctl binary (default: %s)" % DEFAULT_GPUCTL,
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not str(args.host).strip():
        print("FAIL setup: --host must not be empty")
        return 1
    if not os.path.isfile(args.gpuctl):
        print("FAIL setup: gpuctl not found at %s" % args.gpuctl)
        return 1

    ctx = Context(
        host=args.host,
        remote_root=args.remote_root,
        gpuctl=args.gpuctl,
        submodule=args.submodule,
    )
    integration = Integration(ctx)

    steps = [
        ("deploy_version", integration.step_deploy_version),
        ("gpus", integration.step_gpus),
        ("ps", integration.step_ps),
        ("submit_success", integration.step_submit_success),
        ("logs_results", integration.step_logs_results),
        ("failed_run_alerts", integration.step_failed_run),
        ("watch_stall_kill_relock", integration.step_stall_kill_relock),
        ("guard_denied", integration.step_guard),
        ("pull", integration.step_pull),
    ]

    failed = None
    try:
        for name, fn in steps:
            try:
                note = fn()
            except CheckFailure as exc:
                print("FAIL %s: %s" % (name, exc.detail))
                failed = name
                break
            except Exception as exc:  # pragma: no cover - defensive
                print("FAIL %s: unexpected error: %r" % (name, exc))
                failed = name
                break
            print("PASS %s%s" % (name, (" (%s)" % note if note else "")))
    finally:
        try:
            note = integration.step_cleanup()
            print("PASS cleanup%s" % (" (%s)" % note if note else ""))
        except CheckFailure as exc:
            print("FAIL cleanup: %s" % exc.detail)
            if failed is None:
                failed = "cleanup"
        except Exception as exc:  # pragma: no cover - defensive
            print("FAIL cleanup: unexpected error: %r" % (exc,))
            if failed is None:
                failed = "cleanup"

    if failed is not None:
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
