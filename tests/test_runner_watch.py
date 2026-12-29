import argparse
import json
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from tests.loader import load_runner


class RunnerWatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_runner()

    def test_detect_log_events(self):
        self.assertEqual(self.r.detect_log_events("RuntimeError: CUDA out of memory. Tried"), ["oom"])
        self.assertIn("traceback", self.r.detect_log_events("Traceback (most recent call last):"))
        self.assertIn("non_finite", self.r.detect_log_events("epoch 3 loss: nan"))
        self.assertEqual(self.r.detect_log_events("epoch 3 loss: 0.25\n"), [])

    def test_evaluate_watch_sample_events_and_dedupe(self):
        ev, stalled = self.r.evaluate_watch_sample("running", None, 100.0, "", [], 50.0,
                                                   now=1000.0, stall_sec=600.0, already_stalled=False)
        self.assertEqual([e["type"] for e in ev], ["stalled"]); self.assertTrue(stalled)
        ev2, stalled2 = self.r.evaluate_watch_sample("running", None, 100.0, "", [], 50.0,
                                                     now=1100.0, stall_sec=600.0, already_stalled=True)
        self.assertEqual(ev2, []); self.assertTrue(stalled2)

    def test_evaluate_watch_terminal_and_disk(self):
        ev, _ = self.r.evaluate_watch_sample("failed", 3, 100.0, "", [], 95.0, 1000.0, 600.0, False)
        self.assertIn("exit_nonzero", [e["type"] for e in ev])
        ev, _ = self.r.evaluate_watch_sample("succeeded", 0, 100.0, "", [], 50.0, 1000.0, 600.0, False)
        self.assertEqual([e["type"] for e in ev], ["finished"])

    def test_start_watcher_single_instance_and_stale_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            wd = root / "watchers"; wd.mkdir()
            (wd / "r1.pid").write_text("999999")
            with patch.object(self.r.subprocess, "Popen") as popen:
                popen.return_value.pid = 4242
                pid = self.r.start_watcher(root, "r1", self.r.WatchConfig())
            self.assertEqual(pid, 4242)
            with patch.object(self.r, "pid_alive", return_value=True):
                with self.assertRaises(self.r.RunnerError) as cm:
                    self.r.start_watcher(root, "r1", self.r.WatchConfig())
            self.assertEqual(cm.exception.code, "ALREADY_WATCHING")

    def test_read_alerts_offset(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            self.r.append_alert(rd, {"type": "oom", "message": "m"})
            first = self.r.read_alerts(root, "r1")
            self.assertEqual(first["alerts"][0]["type"], "oom")
            self.assertEqual(self.r.read_alerts(root, "r1", after_offset=first["offset"])["alerts"], [])

    # --- additional coverage ---

    def test_detect_log_events_case_insensitive_and_dedup(self):
        text = "cuda OUT OF MEMORY\nCUDA out of memory\nloss=inf\nval: NaN"
        self.assertEqual(self.r.detect_log_events(text), ["oom", "non_finite"])
        self.assertEqual(self.r.detect_log_events("losses=INF"), ["non_finite"])
        self.assertEqual(self.r.detect_log_events("accuracy: 0.9\nval_loss: 0.25"), [])

    def test_has_non_finite_metrics_nested(self):
        self.assertTrue(
            self.r.has_non_finite_metrics([{"loss": 0.1}, {"nested": {"v": [1.0, float("inf")]}}])
        )
        self.assertTrue(self.r.has_non_finite_metrics([{"loss": float("nan")}]))
        self.assertFalse(
            self.r.has_non_finite_metrics(
                [{"loss": 0.5, "step": 3, "acc": None, "name": "nan", "ok": True}]
            )
        )
        self.assertFalse(self.r.has_non_finite_metrics([]))

    def test_evaluate_watch_sample_log_events_and_evidence(self):
        text = "epoch 1\nRuntimeError: CUDA out of memory. Tried to allocate\nTraceback (most recent call last):\nloss: nan"
        ev, stalled = self.r.evaluate_watch_sample(
            "running", None, 999.0, text, [{"loss": 0.5}], 10.0,
            now=1000.0, stall_sec=600.0, already_stalled=False,
        )
        self.assertEqual([e["type"] for e in ev], ["oom", "traceback", "non_finite"])
        self.assertFalse(stalled)
        for e in ev:
            self.assertEqual(set(e.keys()), {"type", "message", "evidence"})
            self.assertLessEqual(len(e["evidence"]), 200)
        self.assertIn("CUDA out of memory", ev[0]["evidence"])
        self.assertIn("Traceback", ev[1]["evidence"])
        self.assertIn("loss: nan", ev[2]["evidence"])

    def test_evaluate_watch_sample_metrics_non_finite_and_disk_threshold(self):
        ev, _ = self.r.evaluate_watch_sample(
            "running", None, 999.0, "", [{"loss": float("nan")}], 10.0,
            1000.0, 600.0, False,
        )
        self.assertEqual([e["type"] for e in ev], ["non_finite"])
        self.assertIn("nan", ev[0]["evidence"].lower())

        ev, _ = self.r.evaluate_watch_sample(
            "running", None, 999.0, "", [], 80.0, 1000.0, 600.0, False,
            disk_warn_pct=75.0,
        )
        self.assertEqual([e["type"] for e in ev], ["disk_high"])
        ev, _ = self.r.evaluate_watch_sample(
            "running", None, 999.0, "", [], 80.0, 1000.0, 600.0, False,
            disk_warn_pct=90.0,
        )
        self.assertEqual(ev, [])

    def test_evaluate_watch_sample_evidence_truncated(self):
        long_line = "Traceback (most recent call last): " + "x" * 500
        ev, _ = self.r.evaluate_watch_sample(
            "running", None, 999.0, long_line, [], 10.0, 1000.0, 600.0, False
        )
        self.assertEqual([e["type"] for e in ev], ["traceback"])
        self.assertEqual(len(ev[0]["evidence"]), 200)

    def test_append_alert_and_read_alerts_incremental(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            self.r.append_alert(rd, {"type": "oom", "message": "m", "evidence": "e"})
            first = self.r.read_alerts(root, "r1")
            self.assertEqual(len(first["alerts"]), 1)
            alert = first["alerts"][0]
            self.assertEqual(alert["run_id"], "r1")
            self.assertIn("ts", alert)
            self.assertEqual(alert["type"], "oom")
            self.r.append_alert(rd, {"type": "finished", "message": "ok"})
            second = self.r.read_alerts(root, "r1", after_offset=first["offset"])
            self.assertEqual([a["type"] for a in second["alerts"]], ["finished"])
            self.assertGreater(second["offset"], first["offset"])

    def test_read_alerts_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.r.read_alerts(pathlib.Path(d), "nope")
        self.assertEqual(out, {"alerts": [], "offset": 0, "size": 0})

    def test_read_alerts_malformed_line_kept_raw(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "alerts.jsonl").write_text('{"type": "oom"}\nnot json\n')
            out = self.r.read_alerts(root, "r1")
        self.assertEqual(out["alerts"], [{"type": "oom"}, {"raw": "not json"}])

    def test_start_watcher_popen_args_and_pid_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); (root / "runs" / "r1").mkdir(parents=True)
            with patch.object(self.r.subprocess, "Popen") as popen:
                popen.return_value.pid = 555
                pid = self.r.start_watcher(
                    root, "r1",
                    self.r.WatchConfig(interval=5.0, stall_sec=60.0, max_seconds=120.0,
                                       disk_warn_pct=85.0),
                )
            self.assertEqual(pid, 555)
            args, kwargs = popen.call_args
            cmd = args[0]
            self.assertEqual(cmd[0], self.r.sys.executable)
            self.assertEqual(cmd[1], self.r.__file__)
            self.assertEqual(cmd[cmd.index("--root") + 1], str(root))
            self.assertEqual(cmd[cmd.index("_watch") + 1], "--run-id")
            self.assertEqual(cmd[cmd.index("--run-id") + 1], "r1")
            self.assertEqual(cmd[cmd.index("--interval") + 1], "5.0")
            self.assertEqual(cmd[cmd.index("--stall-sec") + 1], "60.0")
            self.assertEqual(cmd[cmd.index("--max-seconds") + 1], "120.0")
            self.assertEqual(cmd[cmd.index("--disk-warn-pct") + 1], "85.0")
            self.assertIs(kwargs["stdin"], self.r.subprocess.DEVNULL)
            self.assertIs(kwargs["stdout"], self.r.subprocess.DEVNULL)
            self.assertIs(kwargs["stderr"], self.r.subprocess.DEVNULL)
            self.assertTrue(kwargs["start_new_session"])
            self.assertEqual((root / "watchers" / "r1.pid").read_text().strip(), "555")

    def test_cmd_watch_returns_envelope(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); (root / "runs" / "r1").mkdir(parents=True)
            args = argparse.Namespace(run_id="r1", interval=5.0, stall_sec=60.0,
                                      max_seconds=120.0, disk_warn_pct=85.0)
            with patch.object(self.r, "start_watcher", return_value=777) as sw:
                out = self.r.cmd_watch(args, root)
            self.assertTrue(out["ok"])
            self.assertEqual(out["tool"], "gpu_watch")
            self.assertEqual(out["run_id"], "r1")
            self.assertEqual(out["data"]["watcher_pid"], 777)
            self.assertEqual(sw.call_count, 1)
            cfg = sw.call_args[0][2]
            self.assertEqual(cfg.interval, 5.0)
            self.assertEqual(cfg.stall_sec, 60.0)
            self.assertEqual(cfg.max_seconds, 120.0)
            self.assertEqual(cfg.disk_warn_pct, 85.0)

    def test_cmd_watch_missing_run(self):
        with tempfile.TemporaryDirectory() as d:
            args = argparse.Namespace(run_id="nope", interval=1.0, stall_sec=1.0,
                                      max_seconds=1.0, disk_warn_pct=90.0)
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.cmd_watch(args, pathlib.Path(d))
        self.assertEqual(cm.exception.code, "NOT_FOUND")

    def test_cmd_watch_rejects_bad_interval(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); (root / "runs" / "r1").mkdir(parents=True)
            args = argparse.Namespace(run_id="r1", interval=0.0, stall_sec=1.0,
                                      max_seconds=1.0, disk_warn_pct=90.0)
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.cmd_watch(args, root)
        self.assertEqual(cm.exception.code, "BAD_REQUEST")

    def test_cmd_alerts_envelope(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            self.r.append_alert(rd, {"type": "oom", "message": "m"})
            out = self.r.cmd_alerts(argparse.Namespace(run_id="r1", after_offset=None), root)
            self.assertTrue(out["ok"])
            self.assertEqual(out["tool"], "gpu_alerts")
            self.assertEqual(out["run_id"], "r1")
            self.assertEqual(out["data"]["alerts"][0]["type"], "oom")
            out2 = self.r.cmd_alerts(
                argparse.Namespace(run_id="r1", after_offset=out["data"]["offset"]), root
            )
            self.assertEqual(out2["data"]["alerts"], [])

    def test_watch_loop_terminal_writes_finished_and_cleans_pid(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "succeeded", "exit_code": 0}))
            (rd / "meta.json").write_text(json.dumps({"gpu_ids": []}))
            (rd / "stdout.log").write_text("done\n")
            wd = root / "watchers"; wd.mkdir()
            pidfile = wd / "r1.pid"
            pidfile.write_text(str(os.getpid()))
            self.r.watch_loop(root, "r1", self.r.WatchConfig(interval=0.01, max_seconds=5.0,
                                                             disk_warn_pct=100.0))
            alerts = self.r.read_alerts(root, "r1")["alerts"]
            self.assertEqual([a["type"] for a in alerts], ["finished"])
            self.assertEqual(alerts[0]["run_id"], "r1")
            self.assertFalse(pidfile.exists())

    def test_watch_loop_failed_skips_preexisting_oom_alert(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "failed", "exit_code": 3}))
            (rd / "meta.json").write_text(json.dumps({"gpu_ids": []}))
            (rd / "stdout.log").write_text("RuntimeError: CUDA out of memory. Tried to allocate\n")
            self.r.watch_loop(root, "r1", self.r.WatchConfig(interval=0.01, max_seconds=5.0,
                                                             disk_warn_pct=100.0))
            alerts = self.r.read_alerts(root, "r1")["alerts"]
            self.assertEqual([a["type"] for a in alerts], ["exit_nonzero"])

    def test_watch_loop_metrics_preexisting_non_finite_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "succeeded", "exit_code": 0}))
            (rd / "meta.json").write_text(json.dumps({"gpu_ids": []}))
            (rd / "metrics.jsonl").write_text(json.dumps({"loss": float("nan")}) + "\n")
            self.r.watch_loop(root, "r1", self.r.WatchConfig(interval=0.01, max_seconds=5.0,
                                                             disk_warn_pct=100.0))
            alerts = self.r.read_alerts(root, "r1")["alerts"]
            self.assertEqual([a["type"] for a in alerts], ["finished"])

    def test_watch_loop_alerts_on_newly_appended_content_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "stdout.log").write_text("RuntimeError: CUDA out of memory.\n")
            (rd / "metrics.jsonl").write_text(json.dumps({"loss": float("nan")}) + "\n")
            calls = {"n": 0}

            def fake_refresh(root_arg, run_id):
                calls["n"] += 1
                if calls["n"] == 1:
                    return {"state": "running", "pid": None}
                with open(rd / "stdout.log", "a") as f:
                    f.write("Traceback (most recent call last):\n")
                with open(rd / "metrics.jsonl", "a") as f:
                    f.write(json.dumps({"loss": float("inf")}) + "\n")
                return {"state": "failed", "exit_code": 1}

            with patch.object(self.r, "refresh_run_state", side_effect=fake_refresh):
                self.r.watch_loop(root, "r1", self.r.WatchConfig(
                    interval=0.01, max_seconds=5.0, disk_warn_pct=100.0))
            alerts = self.r.read_alerts(root, "r1")["alerts"]
            types = [a["type"] for a in alerts]
            self.assertEqual(types, ["exit_nonzero", "traceback", "non_finite"])
            self.assertNotIn("oom", types)

    def test_cmd_watch_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            outer = pathlib.Path(d)
            root = outer / "root"; (root / "runs").mkdir(parents=True)
            victim = outer / "victim"; victim.mkdir()
            for bad_id in ["../x", "../../victim"]:
                args = argparse.Namespace(run_id=bad_id, interval=1.0, stall_sec=1.0,
                                          max_seconds=1.0, disk_warn_pct=90.0)
                with self.assertRaises(self.r.RunnerError) as cm:
                    self.r.cmd_watch(args, root)
                self.assertEqual(cm.exception.code, "BAD_REQUEST")
            self.assertFalse((root / "watchers").exists())
            self.assertFalse((root / "x").exists())
            self.assertEqual(list(victim.iterdir()), [])

    def test_watch_loop_stalled_dedup_and_max_seconds(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "meta.json").write_text(json.dumps({"gpu_ids": []}))
            log = rd / "stdout.log"
            log.write_text("x\n")
            os.utime(log, (100.0, 100.0))
            running = {"state": "running", "pid": None}
            with patch.object(self.r, "refresh_run_state", return_value=dict(running)):
                self.r.watch_loop(
                    root, "r1",
                    self.r.WatchConfig(interval=0.01, stall_sec=1.0, max_seconds=0.05,
                                       disk_warn_pct=100.0),
                )
            alerts = self.r.read_alerts(root, "r1")["alerts"]
            self.assertEqual([a["type"] for a in alerts], ["stalled"])

    def test_parser_registers_watch_alerts_and_hidden_watch(self):
        parser = self.r._build_parser()
        args = parser.parse_args(["watch", "--run-id", "r1"])
        self.assertEqual(args.command, "watch")
        self.assertEqual(args.interval, 30.0)
        self.assertEqual(args.stall_sec, 600.0)
        self.assertEqual(args.max_seconds, 7200.0)
        self.assertEqual(args.disk_warn_pct, 90.0)

        args = parser.parse_args(
            ["watch", "--run-id", "r1", "--interval", "1", "--stall-sec", "2",
             "--max-seconds", "10", "--disk-warn-pct", "85"]
        )
        self.assertEqual(args.interval, 1.0)
        self.assertEqual(args.stall_sec, 2.0)

        args = parser.parse_args(["alerts", "--run-id", "r1"])
        self.assertEqual(args.command, "alerts")
        self.assertIsNone(args.after_offset)
        args = parser.parse_args(["alerts", "--run-id", "r1", "--after-offset", "12"])
        self.assertEqual(args.after_offset, 12)

        args = parser.parse_args(["--root", "/tmp/r", "_watch", "--run-id", "r1"])
        self.assertEqual(args.command, "_watch")
        self.assertEqual(str(args.root), "/tmp/r")
        self.assertEqual(args.interval, 30.0)


if __name__ == "__main__":
    unittest.main()
