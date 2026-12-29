import argparse
import json
import os
import pathlib
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tests.loader import load_runner

GPU = [{"index": 0, "name": "A", "uuid": "GPU-aaa", "mem_total_mb": 81920,
        "mem_used_mb": 0, "mem_free_mb": 81920, "util_gpu_pct": 0,
        "temperature_c": 40, "power_draw_w": 10, "power_limit_w": 400, "processes": []}]


class RunnerSubmitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_runner()

    def test_build_cmd_script_contents(self):
        s = self.r.build_cmd_script(pathlib.Path("/r"), pathlib.Path("/work"),
                                    [0], "idr", "python train.py")
        for needle in ["cd /work", "CUDA_VISIBLE_DEVICES=0", "conda activate idr",
                       "RUN_DIR=/r", "python train.py", "exit_code"]:
            self.assertIn(needle, s)

    def test_build_cmd_script_multi_gpu_and_quoting(self):
        s = self.r.build_cmd_script(pathlib.Path("/r"), pathlib.Path("/work"),
                                    [0, 2], "idr", "echo 'hi there'")
        self.assertIn("CUDA_VISIBLE_DEVICES=0,2", s)
        self.assertIn("set -uo pipefail", s)
        self.assertIn("PYTHONUNBUFFERED=1", s)
        self.assertIn("exit 97", s)
        self.assertIn("/r/pid", s)
        self.assertIn("/r/exit_code", s)
        self.assertIn("> /r/stdout.log 2> /r/stderr.log", s)

    def test_submit_creates_run_and_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            with patch.object(self.r, "query_gpus", return_value=GPU), \
                 patch.object(self.r, "spawn_tmux_session") as spawn:
                out = self.r.submit_job(root, "proj", "python train.py", "/work")
            self.assertTrue(out["ok"])
            rid = out["run_id"]; rd = root / "runs" / rid
            for f in ["cmd.sh", "meta.json", "status.json"]:
                self.assertTrue((rd / f).exists(), f)
            self.assertEqual(out["data"]["gpu_ids"], [0])
            self.assertTrue((root / "locks" / "gpu_0.lock").exists())
            spawn.assert_called_once()

    def test_submit_rejects_privilege_before_any_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.submit_job(root, "proj", "cd /x && sudo ls", "/work")
            self.assertEqual(cm.exception.code, "GUARD_DENIED")
            self.assertFalse((root / "runs").exists())
            self.assertFalse((root / "locks").exists())

    def test_submit_spawn_failure_releases_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            with patch.object(self.r, "query_gpus", return_value=GPU), \
                 patch.object(self.r, "spawn_tmux_session", side_effect=RuntimeError("no tmux")):
                with self.assertRaises(self.r.RunnerError) as cm:
                    self.r.submit_job(root, "proj", "python train.py", "/work")
            self.assertEqual(cm.exception.code, "SPAWN_ERROR")
            self.assertFalse((root / "locks" / "gpu_0.lock").exists())

    def test_submit_writes_running_status_and_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            with patch.object(self.r, "query_gpus", return_value=GPU), \
                 patch.object(self.r, "spawn_tmux_session") as spawn:
                out = self.r.submit_job(root, "proj", "python train.py", "/work",
                                        timeout_sec=120)
            rid = out["run_id"]; rd = root / "runs" / rid
            st = json.loads((rd / "status.json").read_text())
            self.assertEqual(st["state"], "running")
            self.assertIsNone(st["pid"])
            self.assertEqual(st["tmux_session"], "gpu_" + rid[-6:])
            self.assertEqual(st["gpu_ids"], [0])
            self.assertIn("started_epoch", st)
            meta = json.loads((rd / "meta.json").read_text())
            self.assertEqual(meta["project"], "proj")
            self.assertEqual(meta["cmd"], "python train.py")
            self.assertEqual(meta["workdir"], "/work")
            self.assertEqual(meta["conda_env"], "idr")
            self.assertEqual(meta["gpu_ids"], [0])
            self.assertEqual(meta["timeout_sec"], 120)
            self.assertEqual(out["data"]["tmux_session"], "gpu_" + rid[-6:])
            self.assertEqual(out["data"]["run_dir"], str(rd))
            self.assertIsNone(out["data"]["pid"])
            self.assertEqual(out["tool"], "gpu_submit")
            script_path = rd / "cmd.sh"
            self.assertEqual(spawn.call_args[0][0], "gpu_" + rid[-6:])
            self.assertEqual(pathlib.Path(spawn.call_args[0][1]), script_path)
            self.assertTrue(script_path.stat().st_mode & 0o111)

    def test_submit_spawn_failure_marks_failed(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            with patch.object(self.r, "query_gpus", return_value=GPU), \
                 patch.object(self.r, "spawn_tmux_session", side_effect=RuntimeError("no tmux")):
                with self.assertRaises(self.r.RunnerError):
                    self.r.submit_job(root, "proj", "python train.py", "/work")
            runs = list((root / "runs").iterdir())
            self.assertEqual(len(runs), 1)
            st = json.loads((runs[0] / "status.json").read_text())
            self.assertEqual(st["state"], "failed")

    def test_submit_rejects_relative_workdir(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.submit_job(pathlib.Path(d), "proj", "python train.py", "relative/dir")
            self.assertEqual(cm.exception.code, "GUARD_DENIED")

    def test_submit_gpu_busy_creates_no_run_dir(self):
        busy = [dict(GPU[0], mem_free_mb=100)]
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            with patch.object(self.r, "query_gpus", return_value=busy):
                with self.assertRaises(self.r.RunnerError) as cm:
                    self.r.submit_job(root, "proj", "python train.py", "/work")
            self.assertEqual(cm.exception.code, "GPU_BUSY")
            self.assertFalse((root / "runs").exists())

    def test_make_run_id_format_and_sanitization(self):
        import datetime
        rid = self.r.make_run_id("my proj/ä!", datetime.datetime(2026, 1, 2, 3, 4, 5))
        self.assertRegex(rid, r"^20260102_030405_[A-Za-z0-9_-]+_[0-9a-f]{6}$")
        self.assertTrue(rid.startswith("20260102_030405_"))

    def test_spawn_tmux_session_command(self):
        with patch.object(self.r, "run_command") as rc:
            rc.return_value.returncode = 0
            rc.return_value.stderr = ""
            self.r.spawn_tmux_session("gpu_abc123", pathlib.Path("/r/cmd.sh"))
        cmd = rc.call_args[0][0]
        self.assertEqual(cmd[:4], ["tmux", "new-session", "-d", "-s"])
        self.assertEqual(cmd[4], "gpu_abc123")
        self.assertEqual(cmd[5:], ["--", "/bin/bash", "/r/cmd.sh"])

    def test_spawn_tmux_session_raises_on_failure(self):
        with patch.object(self.r, "run_command") as rc:
            rc.return_value.returncode = 1
            rc.return_value.stderr = "duplicate session"
            with self.assertRaises(RuntimeError):
                self.r.spawn_tmux_session("gpu_abc123", pathlib.Path("/r/cmd.sh"))

    def test_cmd_submit_cli_parses_gpus(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            args = argparse.Namespace(
                project="proj", cmd="python train.py", workdir="/work",
                conda_env="idr", gpus="0,1", count=1, min_free_mb=4096, timeout=3600,
            )
            with patch.object(self.r, "submit_job", return_value={"ok": True}) as sj:
                out = self.r.cmd_submit(args, root)
            self.assertEqual(out, {"ok": True})
            self.assertEqual(sj.call_args[1]["explicit_gpus"], [0, 1])
            self.assertEqual(sj.call_args[1]["timeout_sec"], 3600)

    def test_build_cmd_script_cd_failure_records_96(self):
        with tempfile.TemporaryDirectory() as d:
            rd = pathlib.Path(d)
            script = rd / "cmd.sh"
            script.write_text(
                self.r.build_cmd_script(rd, rd / "missing_workdir", [0], "idr", "python train.py")
            )
            res = subprocess.run(["bash", str(script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 96)
            self.assertEqual((rd / "exit_code").read_text().strip(), "96")
            self.assertIn("gpu-runner setup error", (rd / "stderr.log").read_text())

    def test_build_cmd_script_conda_failure_records_97(self):
        with tempfile.TemporaryDirectory() as d:
            base = pathlib.Path(d)
            rd = base / "rd"; rd.mkdir()
            work = base / "work"; work.mkdir()
            fake = base / "conda_base"
            (fake / "bin").mkdir(parents=True)
            (fake / "etc" / "profile.d").mkdir(parents=True)
            conda_bin = fake / "bin" / "conda"
            conda_bin.write_text(
                '#!/bin/sh\nif [ "$1" = "info" ]; then echo "%s"; exit 0; fi\nexit 1\n' % fake
            )
            conda_bin.chmod(0o755)
            (fake / "etc" / "profile.d" / "conda.sh").write_text(
                'conda() { if [ "$1" = "activate" ]; then echo "env not found: $2" >&2; return 1; fi; command conda "$@"; }\n'
            )
            script = rd / "cmd.sh"
            script.write_text(
                self.r.build_cmd_script(rd, work, [0], "idr", "python train.py")
            )
            env = dict(os.environ)
            env["PATH"] = "%s:/usr/bin:/bin" % (fake / "bin")
            res = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
            self.assertEqual(res.returncode, 97)
            self.assertEqual((rd / "exit_code").read_text().strip(), "97")
            self.assertIn("conda activate", (rd / "stderr.log").read_text())

    def test_submit_rejects_empty_gpus(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            for gpus in ["", ",", "  "]:
                args = argparse.Namespace(
                    project="proj", cmd="python train.py", workdir="/work",
                    conda_env="idr", gpus=gpus, count=1, min_free_mb=4096, timeout=3600,
                )
                with self.assertRaises(self.r.RunnerError) as cm:
                    self.r.cmd_submit(args, root)
                self.assertEqual(cm.exception.code, "BAD_REQUEST")
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.submit_job(root, "proj", "python train.py", "/work", explicit_gpus=[])
            self.assertEqual(cm.exception.code, "BAD_REQUEST")
            self.assertFalse((root / "runs").exists())
            self.assertFalse((root / "locks").exists())

    def test_submit_rejects_nonpositive_count_before_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            for count in [0, -1]:
                with patch.object(self.r, "query_gpus") as qg:
                    with self.assertRaises(self.r.RunnerError) as cm:
                        self.r.submit_job(root, "proj", "python train.py", "/work", count=count)
                self.assertEqual(cm.exception.code, "BAD_REQUEST")
                qg.assert_not_called()
            self.assertFalse((root / "runs").exists())
            self.assertFalse((root / "locks").exists())

    def test_submit_subcommand_registered(self):
        p = self.r._build_parser()
        args = p.parse_args(["submit", "--project", "p", "--cmd", "python x.py",
                             "--workdir", "/w", "--gpus", "0,1"])
        self.assertEqual(args.command, "submit")
        self.assertEqual(args.conda_env, "idr")
        self.assertEqual(args.gpus, "0,1")


if __name__ == "__main__":
    unittest.main()
