import argparse
import json
import pathlib
import signal
import tempfile
import time
import unittest
from unittest.mock import patch

from tests.loader import load_runner


def make_run(root, run_id="r1", state="running", exit_code=None, timeout_sec=3600, started_epoch=None):
    rd = root / "runs" / run_id; rd.mkdir(parents=True)
    st = {"run_id": run_id, "state": state, "pid": 123, "tmux_session": "gpu_x",
          "started_epoch": started_epoch or time.time(), "started_at": "t"}
    (rd / "status.json").write_text(json.dumps(st))
    (rd / "meta.json").write_text(json.dumps({"run_id": run_id, "gpu_ids": [0], "timeout_sec": timeout_sec}))
    if exit_code is not None:
        (rd / "exit_code").write_text(str(exit_code))
    return rd


class RunnerStateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_runner()

    def test_exit_zero_marks_succeeded_and_releases_lock(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); make_run(root, exit_code=0)
            self.r.try_acquire_gpu_locks(root, [0], "r1")
            with patch.object(self.r, "pid_alive", return_value=False), \
                 patch.object(self.r, "tmux_session_exists", return_value=False):
                st = self.r.refresh_run_state(root, "r1")
            self.assertEqual(st["state"], "succeeded")
            self.assertFalse((root / "locks" / "gpu_0.lock").exists())

    def test_missing_exit_code_is_process_disappeared(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); make_run(root)
            with patch.object(self.r, "pid_alive", return_value=False), \
                 patch.object(self.r, "tmux_session_exists", return_value=False):
                st = self.r.refresh_run_state(root, "r1")
            self.assertEqual(st["state"], "failed")
            self.assertEqual(st["reason"], "process_disappeared")

    def test_timeout_kills_and_marks_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); make_run(root, timeout_sec=10, started_epoch=time.time() - 100)
            with patch.object(self.r, "stop_run_processes", return_value=True) as stop:
                st = self.r.refresh_run_state(root, "r1")
            stop.assert_called_once()
            self.assertEqual(st["state"], "timeout")
            self.assertEqual(st["reason"], "timeout_exceeded")

    def test_alive_stays_running(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); make_run(root)
            with patch.object(self.r, "pid_alive", return_value=True), \
                 patch.object(self.r, "tmux_session_exists", return_value=True):
                self.assertEqual(self.r.refresh_run_state(root, "r1")["state"], "running")

    def test_nonzero_exit_marks_failed(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); make_run(root, exit_code=3)
            self.r.try_acquire_gpu_locks(root, [0], "r1")
            with patch.object(self.r, "pid_alive", return_value=False), \
                 patch.object(self.r, "tmux_session_exists", return_value=False):
                st = self.r.refresh_run_state(root, "r1")
            self.assertEqual(st["state"], "failed")
            self.assertFalse((root / "locks" / "gpu_0.lock").exists())
            saved = json.loads((root / "runs" / "r1" / "status.json").read_text())
            self.assertEqual(saved["state"], "failed")
            self.assertIn("ended_at", saved)

    def test_terminal_state_returned_without_reevaluation(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); make_run(root, state="succeeded")
            with patch.object(self.r, "pid_alive", return_value=False) as pa:
                st = self.r.refresh_run_state(root, "r1")
            pa.assert_not_called()
            self.assertEqual(st["state"], "succeeded")

    def test_missing_pid_falls_back_to_pid_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = make_run(root)
            st = json.loads((rd / "status.json").read_text())
            st.pop("pid")
            (rd / "status.json").write_text(json.dumps(st))
            (rd / "pid").write_text("4321\n")
            with patch.object(self.r, "pid_alive", return_value=True) as pa, \
                 patch.object(self.r, "tmux_session_exists", return_value=True):
                self.assertEqual(self.r.refresh_run_state(root, "r1")["state"], "running")
            pa.assert_called_with(4321)

    def test_helpers_read_status_exit_code_terminal(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            self.assertIsNone(self.r.read_status(root, "nope"))
            rd = make_run(root, exit_code=7)
            self.assertEqual(self.r.run_dir(root, "r1"), rd)
            self.assertEqual(self.r.read_status(root, "r1")["state"], "running")
            self.assertEqual(self.r.read_exit_code(rd), 7)
            self.assertIsNone(self.r.read_exit_code(root / "runs" / "missing"))
            self.assertFalse(self.r.is_terminal({"state": "running"}))
            self.assertTrue(self.r.is_terminal({"state": "timeout"}))

    def test_tmux_session_exists_uses_has_session(self):
        with patch.object(self.r, "run_command") as rc:
            rc.return_value.returncode = 0
            self.assertTrue(self.r.tmux_session_exists("gpu_x"))
            self.assertEqual(rc.call_args[0][0][:2], ["tmux", "has-session"])
        with patch.object(self.r, "run_command", side_effect=OSError("no tmux")):
            self.assertFalse(self.r.tmux_session_exists("gpu_x"))

    def test_stop_run_processes_nothing_returns_false(self):
        with patch.object(self.r, "tmux_session_exists", return_value=False), \
             patch.object(self.r, "pid_alive", return_value=False):
            self.assertFalse(self.r.stop_run_processes(None, None))
            self.assertFalse(self.r.stop_run_processes(999999, "gone"))

    def test_stop_run_processes_kills_tmux_and_process_group(self):
        with patch.object(self.r, "tmux_session_exists", return_value=True), \
             patch.object(self.r, "run_command") as rc, \
             patch.object(self.r, "pid_alive", side_effect=[True, False]), \
             patch.object(self.r.os, "getpgid", return_value=555), \
             patch.object(self.r.os, "killpg") as killpg:
            self.assertTrue(self.r.stop_run_processes(123, "gpu_x", grace=0.1))
        self.assertEqual(rc.call_args[0][0], ["tmux", "kill-session", "-t", "=gpu_x"])
        killpg.assert_called_once_with(555, signal.SIGTERM)

    def test_stop_run_processes_escalates_to_sigkill(self):
        with patch.object(self.r, "tmux_session_exists", return_value=False), \
             patch.object(self.r, "pid_alive", return_value=True), \
             patch.object(self.r.os, "getpgid", return_value=555), \
             patch.object(self.r.os, "killpg") as killpg:
            self.assertTrue(self.r.stop_run_processes(123, None, grace=0.01))
        self.assertEqual(
            [c[0][1] for c in killpg.call_args_list], [signal.SIGTERM, signal.SIGKILL]
        )

    def test_cmd_status_run_id(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); make_run(root, exit_code=0)
            with patch.object(self.r, "pid_alive", return_value=False), \
                 patch.object(self.r, "tmux_session_exists", return_value=False):
                out = self.r.cmd_status(
                    argparse.Namespace(run_id="r1", gpus=False, limit=20), root
                )
            self.assertTrue(out["ok"])
            self.assertEqual(out["data"]["status"]["state"], "succeeded")
            self.assertEqual(out["data"]["meta"]["timeout_sec"], 3600)

    def test_cmd_status_run_id_corrupt_meta_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = make_run(root, exit_code=0)
            (rd / "meta.json").write_text("{not json")
            with patch.object(self.r, "pid_alive", return_value=False), \
                 patch.object(self.r, "tmux_session_exists", return_value=False):
                out = self.r.cmd_status(
                    argparse.Namespace(run_id="r1", gpus=False, limit=20), root
                )
            self.assertTrue(out["ok"])
            self.assertEqual(out["data"]["meta"], {})

    def test_run_id_validation_rejects_traversal_and_bad_chars(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            for bad in ["../../x", "../x", "a/b", "-x", "..", ".", "", "a..b", "x\ny"]:
                with self.assertRaises(self.r.RunnerError) as cm:
                    self.r.run_dir(root, bad)
                self.assertEqual(cm.exception.code, "BAD_REQUEST", bad)
            self.assertEqual(self.r.run_dir(root, "20260101_ok-1.2"), root / "runs" / "20260101_ok-1.2")

    def test_run_id_traversal_subcommands_rejected_and_write_nothing_outside(self):
        with tempfile.TemporaryDirectory() as d:
            outer = pathlib.Path(d)
            root = outer / "root"; (root / "runs").mkdir(parents=True)
            victim = outer / "victim"; victim.mkdir()
            bad_id = "../../victim"
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.cmd_status(
                    argparse.Namespace(run_id=bad_id, gpus=False, limit=20), root
                )
            self.assertEqual(cm.exception.code, "BAD_REQUEST")
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.cmd_kill(
                    argparse.Namespace(run_id=bad_id, tmux_session="", pid=None, grace=0.0), root
                )
            self.assertEqual(cm.exception.code, "BAD_REQUEST")
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.cmd_logs(
                    argparse.Namespace(run_id=bad_id, stream="stdout", metrics=False,
                                       lines=10, offset=None, tmux_session=None), root
                )
            self.assertEqual(cm.exception.code, "BAD_REQUEST")
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.cmd_results(
                    argparse.Namespace(run_id=bad_id, since=None, limit=10), root
                )
            self.assertEqual(cm.exception.code, "BAD_REQUEST")
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.cmd_alerts(
                    argparse.Namespace(run_id=bad_id, after_offset=None), root
                )
            self.assertEqual(cm.exception.code, "BAD_REQUEST")
            self.assertEqual(list(victim.iterdir()), [])
            self.assertFalse((outer / "runs").exists())

    def test_cmd_status_not_found(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.cmd_status(
                    argparse.Namespace(run_id="nope", gpus=False, limit=20),
                    pathlib.Path(d),
                )
            self.assertEqual(cm.exception.code, "NOT_FOUND")

    def test_cmd_status_lists_latest_first_with_limit(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            for rid in ["r1", "r2", "r3"]:
                make_run(root, run_id=rid, state="succeeded")
            out = self.r.cmd_status(
                argparse.Namespace(run_id=None, gpus=False, limit=2), root
            )
            self.assertTrue(out["ok"])
            self.assertEqual([s["run_id"] for s in out["data"]["runs"]], ["r3", "r2"])

    def test_pid_none_live_tmux_stays_running(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = make_run(root)
            st = json.loads((rd / "status.json").read_text())
            st["pid"] = None
            (rd / "status.json").write_text(json.dumps(st))
            with patch.object(self.r, "tmux_session_exists", return_value=True):
                self.assertEqual(self.r.refresh_run_state(root, "r1")["state"], "running")

    def test_pid_none_no_tmux_marks_process_disappeared(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = make_run(root)
            st = json.loads((rd / "status.json").read_text())
            st["pid"] = None
            (rd / "status.json").write_text(json.dumps(st))
            with patch.object(self.r, "tmux_session_exists", return_value=False):
                out = self.r.refresh_run_state(root, "r1")
            self.assertEqual(out["state"], "failed")
            self.assertEqual(out["reason"], "process_disappeared")

    def test_non_numeric_timeout_fields_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = make_run(root)
            st = json.loads((rd / "status.json").read_text())
            st["started_epoch"] = "not-a-number"
            (rd / "status.json").write_text(json.dumps(st))
            (rd / "meta.json").write_text(json.dumps({"gpu_ids": [0], "timeout_sec": "bad"}))
            with patch.object(self.r, "pid_alive", return_value=True), \
                 patch.object(self.r, "tmux_session_exists", return_value=True):
                self.assertEqual(self.r.refresh_run_state(root, "r1")["state"], "running")

    def test_corrupt_meta_does_not_abort_status_listing(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_run(root, run_id="r1", state="succeeded")
            rd2 = make_run(root, run_id="r2", state="running")
            (rd2 / "meta.json").write_text("{not json")
            with patch.object(self.r, "pid_alive", return_value=True), \
                 patch.object(self.r, "tmux_session_exists", return_value=True):
                out = self.r.cmd_status(
                    argparse.Namespace(run_id=None, gpus=False, limit=20), root
                )
            self.assertTrue(out["ok"])
            states = {s["run_id"]: s["state"] for s in out["data"]["runs"]}
            self.assertEqual(states, {"r1": "succeeded", "r2": "running"})

    def test_cmd_status_gpus_dispatches(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(self.r, "cmd_gpus", return_value={"ok": True}) as cg:
                out = self.r.cmd_status(
                    argparse.Namespace(run_id=None, gpus=True, limit=20),
                    pathlib.Path(d),
                )
            cg.assert_called_once()
            self.assertEqual(out, {"ok": True})


if __name__ == "__main__":
    unittest.main()
