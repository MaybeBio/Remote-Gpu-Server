import pathlib
import subprocess
import unittest
from unittest.mock import patch

from tests.loader import load_runner

GPU_CSV = """0, GPU-aaa, NVIDIA A100-SXM4-80GB, 81920, 4096, 77824, 95, 70, 300.5, 400
1, GPU-bbb, NVIDIA A100-SXM4-80GB, 81920, [N/A], 81920, 0, 45, [N/A], 400
"""


class ParseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_runner()

    def test_parse_gpu_csv_handles_na_and_spacing(self):
        gpus = self.r.parse_gpu_csv(GPU_CSV)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["mem_free_mb"], 77824)
        self.assertEqual(gpus[0]["power_draw_w"], 300.5)
        self.assertIsNone(gpus[1]["mem_used_mb"])
        self.assertIsNone(gpus[1]["power_draw_w"])
        self.assertEqual(self.r.parse_gpu_csv(""), [])

    def test_parse_gpu_csv_fields(self):
        gpus = self.r.parse_gpu_csv(GPU_CSV)
        self.assertEqual(
            gpus[0],
            {
                "index": 0,
                "uuid": "GPU-aaa",
                "name": "NVIDIA A100-SXM4-80GB",
                "mem_total_mb": 81920,
                "mem_used_mb": 4096,
                "mem_free_mb": 77824,
                "util_gpu_pct": 95,
                "temperature_c": 70,
                "power_draw_w": 300.5,
                "power_limit_w": 400.0,
            },
        )
        # Short/bad lines are skipped
        self.assertEqual(self.r.parse_gpu_csv("0, GPU-x, name\n\n"), [])

    def test_attach_gpu_processes(self):
        gpus = self.r.parse_gpu_csv(GPU_CSV)
        apps = self.r.parse_compute_apps_csv("123, 1024, GPU-aaa\n456, 2048, GPU-bbb\n")
        self.r.attach_gpu_processes(gpus, apps, lambda pid: {"cmd": "python train.py", "user": "csn"})
        self.assertEqual(gpus[0]["processes"][0]["pid"], 123)
        self.assertEqual(gpus[0]["processes"][0]["used_mem_mb"], 1024)
        self.assertEqual(gpus[0]["processes"][0]["cmd"], "python train.py")
        self.assertEqual(gpus[0]["processes"][0]["user"], "csn")
        self.assertIn("processes", gpus[1])
        # GPU without apps still gets an empty processes list
        gpus2 = self.r.parse_gpu_csv(GPU_CSV)
        self.r.attach_gpu_processes(gpus2, [], lambda pid: {"cmd": None, "user": None})
        self.assertEqual(gpus2[0]["processes"], [])

    def test_parse_compute_apps_csv(self):
        apps = self.r.parse_compute_apps_csv("123, [N/A], GPU-aaa\n")
        self.assertEqual(apps, [{"pid": 123, "used_mem_mb": None, "gpu_uuid": "GPU-aaa"}])
        self.assertEqual(self.r.parse_compute_apps_csv(""), [])

    def test_parse_tmux_panes(self):
        panes = self.r.parse_tmux_panes("train\t0.0\t101\tsleep\n")
        self.assertEqual(
            panes,
            [{"session": "train", "window": 0, "pane": 0, "pane_pid": 101, "current_command": "sleep"}],
        )
        self.assertEqual(self.r.parse_tmux_sessions("a\nb\n"), ["a", "b"])

    def test_parse_tmux_panes_multiple_and_bad_lines(self):
        text = "s1\t1.2\t202\tpython\n\nbadline\n"
        self.assertEqual(
            self.r.parse_tmux_panes(text),
            [{"session": "s1", "window": 1, "pane": 2, "pane_pid": 202, "current_command": "python"}],
        )

    def test_cmd_gpus_uses_nvidia_smi(self):
        with patch.object(self.r, "run_command") as rc, patch.object(
            self.r, "query_gpus", return_value=[{"index": 0, "uuid": "GPU-aaa"}]
        ):
            out = self.r.cmd_gpus(None, pathlib.Path("/tmp"))
        self.assertTrue(out["ok"])
        self.assertEqual(out["tool"], "gpu_status")
        self.assertEqual(out["data"]["gpus"][0]["index"], 0)

    def test_query_gpus_runs_both_queries(self):
        gpu_res = subprocess.CompletedProcess([], 0, GPU_CSV, "")
        app_res = subprocess.CompletedProcess([], 0, "123, 1024, GPU-aaa\n", "")
        with patch.object(self.r, "run_command", side_effect=[gpu_res, app_res]) as rc:
            gpus = self.r.query_gpus()
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["processes"][0]["pid"], 123)
        self.assertIn("--query-gpu=", rc.call_args_list[0][0][0][1])
        self.assertIn("--query-compute-apps=", rc.call_args_list[1][0][0][1])

    def test_query_gpus_app_query_failure_is_not_fatal(self):
        gpu_res = subprocess.CompletedProcess([], 0, GPU_CSV, "")
        app_res = subprocess.CompletedProcess([], 1, "", "boom")
        with patch.object(self.r, "run_command", side_effect=[gpu_res, app_res]):
            gpus = self.r.query_gpus()
        self.assertEqual(gpus[0]["processes"], [])

    def test_query_gpus_failure_raises_runner_error(self):
        with patch.object(
            self.r, "run_command", return_value=subprocess.CompletedProcess([], 1, "", "no driver")
        ):
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.query_gpus()
        self.assertEqual(cm.exception.code, "GPU_QUERY_ERROR")
        self.assertTrue(cm.exception.retryable)

    def test_query_gpus_missing_binary_raises_runner_error(self):
        with patch.object(self.r, "run_command", side_effect=FileNotFoundError("nvidia-smi")):
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.query_gpus()
        self.assertEqual(cm.exception.code, "GPU_QUERY_ERROR")
        self.assertTrue(cm.exception.retryable)

    def test_cmd_ps_lists_tmux_panes_with_tail(self):
        def fake_run(cmd, timeout=15):
            if cmd[:2] == ["tmux", "list-sessions"]:
                return subprocess.CompletedProcess(cmd, 0, "train\n", "")
            if cmd[:2] == ["tmux", "list-panes"]:
                return subprocess.CompletedProcess(cmd, 0, "train\t0.0\t101\tsleep\n", "")
            if cmd[:2] == ["tmux", "capture-pane"]:
                return subprocess.CompletedProcess(cmd, 0, "line1\nline2\n", "")
            raise AssertionError("unexpected command: %r" % (cmd,))

        gpus = [{"index": 0, "uuid": "GPU-aaa", "processes": [
            {"pid": 123, "used_mem_mb": 1024, "cmd": "python train.py", "user": "csn"}
        ]}]
        with patch.object(self.r, "run_command", side_effect=fake_run) as rc, patch.object(
            self.r, "query_gpus", return_value=gpus
        ):
            out = self.r.cmd_ps(None, pathlib.Path("/tmp"))
        self.assertTrue(out["ok"])
        self.assertEqual(out["tool"], "gpu_ps")
        data = out["data"]
        self.assertTrue(data["tmux_available"])
        self.assertEqual(data["sessions"], ["train"])
        self.assertEqual(len(data["tmux"]), 1)
        self.assertEqual(data["tmux"][0]["session"], "train")
        self.assertEqual(data["tmux"][0]["pane_pid"], 101)
        self.assertEqual(data["tmux"][0]["tail"], ["line1", "line2"])
        self.assertEqual(len(data["gpu_processes"]), 1)
        self.assertEqual(data["gpu_processes"][0]["pid"], 123)
        self.assertFalse(data["gpu_processes"][0]["managed"])
        # capture-pane invoked with session:window.pane target
        cap_cmds = [c[0][0] for c in rc.call_args_list if c[0][0][:2] == ["tmux", "capture-pane"]]
        self.assertEqual(cap_cmds[0][4], "train:0.0")

    def test_cmd_ps_tmux_unavailable(self):
        with patch.object(self.r, "run_command", side_effect=FileNotFoundError("tmux")), patch.object(
            self.r, "query_gpus", return_value=[]
        ):
            out = self.r.cmd_ps(None, pathlib.Path("/tmp"))
        self.assertTrue(out["ok"])
        self.assertEqual(out["tool"], "gpu_ps")
        self.assertFalse(out["data"]["tmux_available"])
        self.assertEqual(out["data"]["tmux"], [])
        self.assertEqual(out["data"]["gpu_processes"], [])

    def test_cmd_ps_tmux_nonzero_exit(self):
        with patch.object(
            self.r, "run_command",
            return_value=subprocess.CompletedProcess([], 1, "", "no server running"),
        ), patch.object(self.r, "query_gpus", return_value=[]):
            out = self.r.cmd_ps(None, pathlib.Path("/tmp"))
        self.assertTrue(out["ok"])
        self.assertFalse(out["data"]["tmux_available"])
        self.assertEqual(out["data"]["tmux"], [])


if __name__ == "__main__":
    unittest.main()
