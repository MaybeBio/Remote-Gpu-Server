import argparse
import json
import pathlib
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tests.loader import load_runner


class RunnerMiscTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_runner()

    def test_cmd_kill_run_marks_killed_and_unlocks(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "running", "pid": 123, "tmux_session": "s1"}))
            (rd / "meta.json").write_text(json.dumps({"gpu_ids": [0]}))
            self.r.try_acquire_gpu_locks(root, [0], "r1")
            with patch.object(self.r, "stop_run_processes", return_value=True) as stop:
                out = self.r.cmd_kill(argparse.Namespace(run_id="r1", tmux_session="", pid=None, grace=1.0), root)
            self.assertTrue(out["ok"])
            self.assertEqual(out["data"]["state"], "killed")
            self.assertFalse((root / "locks" / "gpu_0.lock").exists())
            stop.assert_called_once()

    def test_cmd_kill_missing(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.cmd_kill(argparse.Namespace(run_id="nope", tmux_session="", pid=None, grace=1.0), pathlib.Path(d))
            self.assertEqual(cm.exception.code, "NOT_FOUND")

    def test_kill_tmux_session_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(self.r, "run_command") as rc:
                self.r.cmd_kill(argparse.Namespace(run_id="", tmux_session="train", pid=None, grace=1.0), pathlib.Path(d))
            self.assertEqual(rc.call_args[0][0][:3], ["tmux", "kill-session", "-t"])

    def test_collect_results(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "succeeded", "started_epoch": 1.0}))
            (rd / "meta.json").write_text(json.dumps({"workdir": str(root / "work"), "gpu_ids": []}))
            (rd / "metrics.jsonl").write_text('{"loss": 0.1}\n{"loss": 0.2}\n')
            w = root / "work"; w.mkdir(); (w / "best.pth").write_bytes(b"x")
            out = self.r.collect_results(root, "r1")
            self.assertEqual(out["last_metric"], {"loss": 0.2})
            self.assertTrue(any(f["name"] == "best.pth" for f in out["workdir_recent"]))
            self.assertTrue(any(f["name"] == "status.json" for f in out["run_files"]))

    def test_cmd_kill_pid_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(self.r, "stop_run_processes", return_value=True) as stop:
                out = self.r.cmd_kill(
                    argparse.Namespace(run_id="", tmux_session="", pid=4321, grace=1.0),
                    pathlib.Path(d),
                )
            self.assertTrue(out["ok"])
            stop.assert_called_once_with(4321, None, 1.0, process_group=False)

    def test_stop_run_processes_manual_pid_not_group_leader(self):
        with patch.object(self.r, "pid_alive", return_value=True), \
             patch.object(self.r.os, "getpgid", return_value=999), \
             patch.object(self.r.os, "killpg") as killpg, \
             patch.object(self.r.os, "kill") as kill:
            self.assertTrue(self.r.stop_run_processes(123, None, grace=0.0, process_group=False))
        killpg.assert_not_called()
        self.assertEqual(
            [c[0] for c in kill.call_args_list], [(123, signal.SIGTERM), (123, signal.SIGKILL)]
        )

    def test_stop_run_processes_manual_pid_group_leader_uses_killpg(self):
        with patch.object(self.r, "pid_alive", side_effect=[True, False]), \
             patch.object(self.r.os, "getpgid", return_value=123), \
             patch.object(self.r.os, "killpg") as killpg, \
             patch.object(self.r.os, "kill") as kill:
            self.assertTrue(self.r.stop_run_processes(123, None, grace=0.05, process_group=False))
        killpg.assert_called_once_with(123, signal.SIGTERM)
        kill.assert_not_called()

    def test_kill_tmux_session_oserror_is_not_found(self):
        with tempfile.TemporaryDirectory() as d:
            for exc in [OSError("tmux missing"), subprocess.TimeoutExpired("tmux", 15)]:
                with patch.object(self.r, "run_command", side_effect=exc):
                    with self.assertRaises(self.r.RunnerError) as cm:
                        self.r.cmd_kill(
                            argparse.Namespace(run_id="", tmux_session="train", pid=None, grace=1.0),
                            pathlib.Path(d),
                        )
                self.assertEqual(cm.exception.code, "NOT_FOUND")

    def test_cmd_kill_no_target_not_found(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.cmd_kill(
                    argparse.Namespace(run_id="", tmux_session="", pid=None, grace=1.0),
                    pathlib.Path(d),
                )
            self.assertEqual(cm.exception.code, "NOT_FOUND")

    def test_collect_results_missing_run_not_found(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.collect_results(pathlib.Path(d), "nope")
            self.assertEqual(cm.exception.code, "NOT_FOUND")

    def test_collect_results_since_and_limit(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "succeeded", "started_epoch": 1.0}))
            w = root / "work"; w.mkdir()
            (rd / "meta.json").write_text(json.dumps({"workdir": str(w), "gpu_ids": []}))
            old = w / "old.txt"; old.write_text("o")
            import os
            os.utime(old, (10, 10))
            for name in ("a.txt", "b.txt", "c.txt"):
                (w / name).write_text(name)
            out = self.r.collect_results(root, "r1", limit=2, since=100.0)
            names = [f["name"] for f in out["workdir_recent"]]
            self.assertEqual(len(names), 2)
            self.assertNotIn("old.txt", names)
            self.assertIsNone(out["last_metric"])

    def test_cmd_results_envelope(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "succeeded", "started_epoch": 1.0}))
            (rd / "meta.json").write_text(json.dumps({"workdir": str(root / "work"), "gpu_ids": []}))
            out = self.r.cmd_results(
                argparse.Namespace(run_id="r1", since=None, limit=50), root
            )
            self.assertTrue(out["ok"])
            self.assertEqual(out["tool"], "gpu_results")
            self.assertEqual(out["run_id"], "r1")

    def test_cmd_kill_run_stops_watcher_and_cleans_pid(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "running", "pid": 123}))
            (rd / "meta.json").write_text(json.dumps({"gpu_ids": []}))
            watchers = root / "watchers"; watchers.mkdir()
            import os, signal
            pid_file = watchers / "r1.pid"; pid_file.write_text("999999")
            with patch.object(self.r, "stop_run_processes", return_value=True), \
                 patch.object(self.r, "pid_alive", return_value=True), \
                 patch.object(self.r, "_signal_pid") as sig:
                out = self.r.cmd_kill(
                    argparse.Namespace(run_id="r1", tmux_session="", pid=None, grace=0.0), root
                )
            self.assertTrue(out["ok"])
            self.assertFalse(pid_file.exists())
            calls = [c[0][1] for c in sig.call_args_list]
            self.assertIn(signal.SIGTERM, calls)
            self.assertIn(signal.SIGKILL, calls)

    def test_cmd_kill_nonexistent_pid_not_found(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(self.r, "stop_run_processes", return_value=False):
                with self.assertRaises(self.r.RunnerError) as cm:
                    self.r.cmd_kill(
                        argparse.Namespace(run_id="", tmux_session="", pid=99999, grace=1.0),
                        pathlib.Path(d),
                    )
            self.assertEqual(cm.exception.code, "NOT_FOUND")

    def test_cmd_kill_terminal_run_preserves_state(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps(
                {"state": "succeeded", "pid": 123, "exit_code": 0, "started_epoch": 1.0}
            ))
            (rd / "meta.json").write_text(json.dumps({"gpu_ids": [0]}))
            self.r.try_acquire_gpu_locks(root, [0], "r1")
            with patch.object(self.r, "stop_run_processes") as stop:
                out = self.r.cmd_kill(
                    argparse.Namespace(run_id="r1", tmux_session="", pid=None, grace=1.0), root
                )
            self.assertTrue(out["ok"])
            self.assertEqual(out["data"]["state"], "succeeded")
            self.assertTrue(out["data"].get("already_terminal"))
            self.assertFalse((root / "locks" / "gpu_0.lock").exists())
            stop.assert_not_called()
            saved = json.loads((rd / "status.json").read_text())
            self.assertEqual(saved["state"], "succeeded")
            self.assertEqual(saved["exit_code"], 0)

    def test_cli_registers_kill_and_results(self):
        parser = self.r._build_parser()
        args = parser.parse_args(["kill", "--run-id", "r1", "--grace", "2.5"])
        self.assertEqual(args.run_id, "r1")
        self.assertAlmostEqual(args.grace, 2.5)
        args = parser.parse_args(["results", "--run-id", "r1", "--limit", "5", "--since", "10"])
        self.assertEqual(args.limit, 5)
        self.assertAlmostEqual(args.since, 10.0)
