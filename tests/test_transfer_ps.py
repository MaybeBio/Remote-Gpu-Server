import subprocess
import unittest
from unittest.mock import patch

from gpuctl import psview, transfer


def cp(cmd, rc=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(cmd, rc, stdout, stderr)


class TransferTest(unittest.TestCase):
    def test_build_push_and_pull(self):
        cmd = transfer.build_push_command("csn@pcdh", "local.py", "/home/csn/x.py")
        self.assertEqual(cmd[0], "rsync")
        self.assertIn("--partial", cmd)
        self.assertEqual(cmd[-2], "local.py")
        self.assertEqual(cmd[-1], "csn@pcdh:/home/csn/x.py")

        cmd = transfer.build_pull_command("csn@pcdh", "/home/csn/x.log", "./x.log")
        self.assertEqual(cmd[-2], "csn@pcdh:/home/csn/x.log")
        self.assertEqual(cmd[-1], "./x.log")

    def test_excludes(self):
        cmd = transfer.build_push_command(
            "csn@pcdh", "dir", "/r", excludes=["*.pth", "__pycache__"]
        )
        self.assertEqual(cmd.count("--exclude"), 2)
        self.assertIn("*.pth", cmd)

    def test_push_missing_local_raises(self):
        with self.assertRaises(FileNotFoundError):
            transfer.push("csn@pcdh", "/no/such/file", "/r")

    def test_push_and_pull_run(self):
        seen = {}

        def fake(cmd):
            seen["cmd"] = cmd
            return cp(cmd, 0)

        calls = []

        def fake2(cmd, **kw):
            calls.append(cmd)
            return cp(cmd, 0)

        with patch("os.path.exists", return_value=True):
            res = transfer.push("csn@pcdh", "a.py", "/r/sub/a.py", runner=fake2)
        self.assertEqual(res.returncode, 0)
        self.assertIn("mkdir -p /r/sub", calls[0][-1])
        self.assertEqual(calls[-1][-1], "csn@pcdh:/r/sub/a.py")

        res = transfer.pull("csn@pcdh", "/r/x", "/tmp/gpuctl_pull_test/x", runner=fake)
        self.assertEqual(res.returncode, 0)
        self.assertEqual(seen["cmd"][-2], "csn@pcdh:/r/x")


class PsViewTest(unittest.TestCase):
    def test_collect_and_format(self):
        def fake(cmd, **kw):
            remote = cmd[-1]
            if "list-sessions" in remote:
                return cp(cmd, 0, stdout="work\t1\t1\nt001\t0\t1\n")
            if "list-panes" in remote:
                return cp(cmd, 0, stdout="work\t0.0\t100\tbash\nt001\t0.0\t200\tpython\n")
            if "--query-gpu=index" in remote:
                return cp(cmd, 0, stdout="0, GPU-aaa, NVIDIA RTX 4080, 9756, 16376, 100\n")
            if "query-compute-apps" in remote:
                return cp(cmd, 0, stdout="200, 9756, GPU-aaa\n")
            return cp(cmd, 1)

        info = psview.collect_ps("csn@pcdh", runner=fake)
        self.assertEqual(len(info["sessions"]), 2)
        self.assertTrue(info["sessions"][0]["attached"])
        self.assertEqual(info["gpus"][0]["mem_total_mb"], "16376")
        self.assertEqual(info["gpu_processes"][0]["pid"], "200")
        text = psview.format_ps(info)
        self.assertIn("work (attached)", text)
        self.assertIn("t001:0.0 pid=200 cmd=python", text)
        self.assertIn("NVIDIA RTX 4080", text)

    def test_collect_ps_without_tmux_or_gpu(self):
        info = psview.collect_ps("csn@pcdh", runner=lambda cmd, **kw: cp(cmd, 1))
        self.assertEqual(info["sessions"], [])
        text = psview.format_ps(info)
        self.assertIn("(none)", text)
        self.assertIn("(none or nvidia-smi unavailable)", text)


if __name__ == "__main__":
    unittest.main()
