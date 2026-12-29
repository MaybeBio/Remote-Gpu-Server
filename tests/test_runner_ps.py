import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from tests.loader import load_runner


def make_run(root, run_id, state, pid=None, pid_file=None):
    rd = root / "runs" / run_id
    rd.mkdir(parents=True)
    status = {"run_id": run_id, "state": state}
    if pid is not None:
        status["pid"] = pid
    (rd / "status.json").write_text(json.dumps(status))
    if pid_file is not None:
        (rd / "pid").write_text(str(pid_file))
    return rd


class RunnerPsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_runner()

    def test_managed_run_map(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_run(root, "runA", "running", pid=123)
            make_run(root, "runB", "succeeded", pid=456)
            corrupt = root / "runs" / "bad"
            corrupt.mkdir(parents=True)
            (corrupt / "status.json").write_text("{not json")
            self.assertEqual(self.r.managed_run_map(root), {123: "runA"})

    def test_managed_run_map_pid_file_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_run(root, "runC", "running", pid_file=789)
            self.assertEqual(self.r.managed_run_map(root), {789: "runC"})

    def test_managed_run_map_missing_runs_dir(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.r.managed_run_map(pathlib.Path(d)), {})

    def test_cmd_ps_marks_managed_process(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_run(root, "runA", "running", pid=123)
            gpus = [{
                "index": 0,
                "uuid": "GPU-aaa",
                "processes": [
                    {"pid": 123, "used_mem_mb": 1024, "cmd": "python train.py", "user": "csn"},
                    {"pid": 999, "used_mem_mb": 2048, "cmd": "python manual.py", "user": "csn"},
                ],
            }]
            with patch.object(self.r, "query_gpus", return_value=gpus), patch.object(
                self.r, "_collect_tmux_panes", return_value=(True, [], [])
            ):
                out = self.r.cmd_ps(None, root)
            self.assertTrue(out["ok"])
            procs = out["data"]["gpu_processes"]
            self.assertEqual(len(procs), 2)
            self.assertIs(procs[0]["managed"], True)
            self.assertEqual(procs[0]["run_id"], "runA")
            self.assertIs(procs[1]["managed"], False)
            self.assertIsNone(procs[1]["run_id"])

    def _run_ps(self, root, processes, environ=None, cmdline=None, ppid_map=None):
        gpus = [{"index": 0, "uuid": "GPU-aaa", "processes": processes}]
        with patch.object(self.r, "query_gpus", return_value=gpus), patch.object(
            self.r, "_collect_tmux_panes", return_value=(True, [], [])
        ), patch.object(
            self.r, "_read_proc_environ", side_effect=lambda pid: (environ or {}).get(pid)
        ), patch.object(
            self.r, "_read_proc_cmdline", side_effect=lambda pid: (cmdline or {}).get(pid)
        ), patch.object(
            self.r, "_read_ppid_map", return_value=ppid_map or {}
        ):
            return self.r.cmd_ps(None, root)

    def test_cmd_ps_marks_python_child_via_run_dir_environ(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_run(root, "runA", "running", pid=100)
            run_dir_path = root / "runs" / "runA"
            out = self._run_ps(
                root,
                [{"pid": 200, "used_mem_mb": 1024}],
                environ={200: "PATH=/bin\0RUN_DIR=%s\0" % run_dir_path},
                cmdline={200: "python train.py"},
            )
            proc = out["data"]["gpu_processes"][0]
            self.assertIs(proc["managed"], True)
            self.assertEqual(proc["run_id"], "runA")

    def test_cmd_ps_marks_descendant_of_run_pid(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_run(root, "runA", "running", pid=100)
            out = self._run_ps(
                root,
                [{"pid": 300, "used_mem_mb": 1024}],
                environ={300: ""},
                cmdline={300: "python train.py"},
                ppid_map={300: 250, 250: 100, 100: 1},
            )
            proc = out["data"]["gpu_processes"][0]
            self.assertIs(proc["managed"], True)
            self.assertEqual(proc["run_id"], "runA")

    def test_cmd_ps_unrelated_process_not_managed(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_run(root, "runA", "running", pid=100)
            out = self._run_ps(
                root,
                [{"pid": 400, "used_mem_mb": 1024}],
                environ={400: "PATH=/bin\0"},
                cmdline={400: "python manual.py"},
                ppid_map={400: 1},
            )
            proc = out["data"]["gpu_processes"][0]
            self.assertIs(proc["managed"], False)
            self.assertIsNone(proc["run_id"])

    def test_cmd_ps_terminal_run_pid_not_managed(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_run(root, "runB", "succeeded", pid=500)
            run_dir_path = root / "runs" / "runB"
            out = self._run_ps(
                root,
                [{"pid": 500, "used_mem_mb": 1024}],
                environ={500: "RUN_DIR=%s\0" % run_dir_path},
                cmdline={500: "python train.py"},
                ppid_map={500: 1},
            )
            proc = out["data"]["gpu_processes"][0]
            self.assertIs(proc["managed"], False)
            self.assertIsNone(proc["run_id"])

    def test_cmd_ps_marks_process_by_run_id_in_cmdline(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            make_run(root, "runA", "running", pid=100)
            out = self._run_ps(
                root,
                [{"pid": 600, "used_mem_mb": 1024}],
                environ={600: ""},
                cmdline={600: "python /data/runs/runA/train.py"},
                ppid_map={600: 1},
            )
            proc = out["data"]["gpu_processes"][0]
            self.assertIs(proc["managed"], True)
            self.assertEqual(proc["run_id"], "runA")


if __name__ == "__main__":
    unittest.main()
