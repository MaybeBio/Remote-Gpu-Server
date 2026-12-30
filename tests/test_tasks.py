import subprocess
import unittest
from unittest.mock import patch

from typer.testing import CliRunner

from gpuctl import cli, tasks

runner = CliRunner()


def cp(cmd, rc=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(cmd, rc, stdout, stderr)


class TasksUnitTest(unittest.TestCase):
    def test_validate_name(self):
        for ok in ["t001", "run-1", "a.b"]:
            self.assertEqual(tasks.validate_name(ok), ok)
        for bad in ["", "../x", "a/b", "a..b", "-x", "a b"]:
            with self.assertRaises(tasks.TaskError):
                tasks.validate_name(bad)

    def test_build_task_script_paths_and_modes(self):
        s = tasks.build_task_script("t001", ["python", "train.py"], shell=False)
        self.assertIn("/tmp/gpuctl/t001.log", s)
        self.assertIn("/tmp/gpuctl/t001.rc", s)
        self.assertIn("python train.py", s)
        s = tasks.build_task_script("t002", ["echo hi | wc -l"], shell=True)
        self.assertIn("echo hi | wc -l", s)
        self.assertNotIn("'echo hi | wc -l'", s)

    def test_next_task_name_scans_files_and_sessions(self):
        def fake(cmd, **kw):
            remote = cmd[-1]
            if remote.startswith("ls -1"):
                return cp(cmd, rc=0, stdout="t001.log\nt002.rc\nfoo.txt\n")
            if "tmux list-sessions" in remote:
                return cp(cmd, rc=0, stdout="work\nt005\n")
            return cp(cmd, rc=1)

        self.assertEqual(tasks.next_task_name("csn@pcdh", runner=fake), "t006")
        self.assertEqual(
            tasks.next_task_name(
                "csn@pcdh", runner=lambda cmd, **kw: cp(cmd, rc=1)
            ),
            "t001",
        )

    def test_start_task_constructs_detached_session(self):
        calls = []

        def fake(cmd, **kw):
            remote = cmd[-1]
            calls.append(remote)
            if "has-session" in remote:
                return cp(cmd, rc=1)
            return cp(cmd, rc=0)

        got = tasks.start_task(
            "csn@pcdh", "t001", ["python", "train.py"], runner=fake
        )
        self.assertEqual(got, "t001")
        new = [c for c in calls if "new-session" in c][0]
        self.assertIn("new-session -d -s t001", new)
        self.assertIn("/tmp/gpuctl/t001.log", new)
        self.assertIn("/tmp/gpuctl/t001.rc", new)

    def test_start_task_rejects_existing_session(self):
        def fake(cmd, **kw):
            return cp(cmd, rc=0)

        with self.assertRaises(tasks.TaskError):
            tasks.start_task("csn@pcdh", "t001", ["true"], runner=fake)

    def test_read_rc_and_log(self):
        def fake(cmd, **kw):
            remote = cmd[-1]
            if remote.endswith(".rc"):
                return cp(cmd, rc=0, stdout="3\n")
            if remote.endswith(".log"):
                return cp(cmd, rc=0, stdout="a\nb\nc\n")
            return cp(cmd, rc=1)

        self.assertEqual(tasks.read_rc("csn@pcdh", "t001", runner=fake), 3)
        self.assertEqual(tasks.read_log("csn@pcdh", "t001", runner=fake), "a\nb\nc\n")
        self.assertEqual(tasks.read_log("csn@pcdh", "t001", lines=2, runner=fake), "b\nc\n")

    def test_task_status_states(self):
        def fake_running(cmd, **kw):
            remote = cmd[-1]
            if remote.endswith(".rc"):
                return cp(cmd, rc=1)
            if "has-session" in remote:
                return cp(cmd, rc=0)
            if remote.startswith("wc -c"):
                return cp(cmd, rc=0, stdout="42 /tmp/gpuctl/t001.log\n")
            return cp(cmd, rc=1)

        info = tasks.task_status("csn@pcdh", "t001", runner=fake_running)
        self.assertEqual(info["state"], "running")
        self.assertIsNone(info["rc"])
        self.assertEqual(info["log_bytes"], 42)
        self.assertIn("running", tasks.format_status(info))

        def fake_done(cmd, **kw):
            remote = cmd[-1]
            if remote.endswith(".rc"):
                return cp(cmd, rc=0, stdout="0\n")
            return cp(cmd, rc=1)

        info = tasks.task_status("csn@pcdh", "t002", runner=fake_done)
        self.assertEqual(info["state"], "finished")
        self.assertEqual(info["rc"], 0)

    def test_wait_task_returns_rc(self):
        state = {"polls": 0}

        def fake(cmd, **kw):
            state["polls"] += 1
            if state["polls"] < 3:
                return cp(cmd, rc=1)
            return cp(cmd, rc=0, stdout="0\n")

        rc = tasks.wait_task("csn@pcdh", "t001", runner=fake, sleep=lambda _: None)
        self.assertEqual(rc, 0)

    def test_wait_task_timeout(self):
        ticks = iter([0.0, 0.0, 2.0, 2.0])

        with self.assertRaises(tasks.TaskTimeout):
            tasks.wait_task(
                "csn@pcdh",
                "t001",
                timeout=1.0,
                runner=lambda cmd, **kw: cp(cmd, rc=1),
                sleep=lambda _: None,
                clock=lambda: next(ticks, 2.0),
            )

    def test_follow_task_streams_and_returns_rc(self):
        chunks = iter(["he", "hello\n"])
        state = {"rc_seen": 0}

        def fake(cmd, **kw):
            remote = cmd[-1]
            if remote.endswith(".log"):
                return cp(cmd, rc=0, stdout=next(chunks, "hello\n"))
            if remote.endswith(".rc"):
                state["rc_seen"] += 1
                if state["rc_seen"] < 3:
                    return cp(cmd, rc=1)
                return cp(cmd, rc=0, stdout="0\n")
            return cp(cmd, rc=1)

        out = []
        rc = tasks.follow_task(
            "csn@pcdh", "t001", runner=fake, sleep=lambda _: None, write=out.append
        )
        self.assertEqual(rc, 0)
        self.assertEqual("".join(out), "hello\n")


class CliTasksTest(unittest.TestCase):
    def test_push_and_pull_dispatch(self):
        with patch.object(cli, "transfer_push", return_value=cp([], 0)) as tp:
            res = runner.invoke(cli.app, ["--push", "a.py", "/home/csn/a.py"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(tp.call_args[0][1:], ("a.py", "/home/csn/a.py"))

        with patch.object(cli, "transfer_pull", return_value=cp([], 0)) as tl:
            res = runner.invoke(cli.app, ["--pull", "/home/csn/x.log", "./x.log"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(tl.call_args[0][1:], ("/home/csn/x.log", "./x.log"))

    def test_ps_dispatch(self):
        with patch.object(cli, "collect_ps", return_value={
            "sessions": [], "panes": [], "gpus": [], "gpu_processes": []
        }):
            res = runner.invoke(cli.app, ["--ps"])
        self.assertEqual(res.exit_code, 0)
        self.assertIn("tmux sessions:", res.output)

    def test_run_logs_status_wait_dispatch(self):
        with patch.object(cli, "start_task", return_value="t001") as st, \
             patch.object(cli, "next_task_name", return_value="t001"):
            res = runner.invoke(cli.app, ["--run", "python", "train.py"])
        self.assertEqual(res.exit_code, 0)
        self.assertIn("started t001", res.output)
        self.assertEqual(st.call_args[0][1], "t001")

        with patch.object(cli, "start_task", return_value="t001"), \
             patch.object(cli, "follow_task", return_value=0):
            res = runner.invoke(cli.app, ["--run", "--name", "t001", "--fg", "true"])
        self.assertEqual(res.exit_code, 0)

        with patch.object(cli, "read_log", return_value="logline\n"):
            res = runner.invoke(cli.app, ["--logs", "t001"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.output, "logline\n")

        with patch.object(cli, "task_status", return_value={
            "name": "t001", "state": "finished", "rc": 0, "running": False,
            "log": "/tmp/gpuctl/t001.log", "rc_file": "/tmp/gpuctl/t001.rc",
            "log_bytes": 10,
        }):
            res = runner.invoke(cli.app, ["--status", "t001"])
        self.assertEqual(res.exit_code, 0)
        self.assertIn("finished rc=0", res.output)

        with patch.object(cli, "wait_task", return_value=7):
            res = runner.invoke(cli.app, ["--wait", "t001", "--timeout", "5"])
        self.assertEqual(res.exit_code, 7)

    def test_run_guard_blocks_privilege(self):
        with patch.object(cli, "start_task") as st:
            res = runner.invoke(cli.app, ["--run", "sudo", "ls"])
        self.assertEqual(res.exit_code, 126)
        st.assert_not_called()


if __name__ == "__main__":
    unittest.main()
