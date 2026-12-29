import io
import json
import os
import pathlib
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from tests.loader import load_gpuctl


class GpuctlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load_gpuctl()

    def test_build_ssh_command(self):
        cmd = self.g.build_ssh_command("csn@pcdh", "~/.local/bin/gpu-runner", ["submit", "--cmd", "python a b.py"])
        self.assertEqual(cmd[0], "ssh")
        self.assertEqual(cmd[-2], "csn@pcdh")
        self.assertIn("BatchMode=yes", cmd)
        self.assertIn("ControlMaster=auto", cmd)
        self.assertIn("'python a b.py'", cmd[-1])

    def test_map_ssh_errors(self):
        out = self.g.map_ssh_result("gpu_status", 255, "", "ssh: connect to host pcdh port 22: Connection timed out")
        self.assertEqual(out["error"]["code"], "SSH_UNREACHABLE")
        self.assertTrue(out["error"]["retryable"])
        out = self.g.map_ssh_result("gpu_status", 127, "", "bash: /home/csn/.local/bin/gpu-runner: No such file or directory")
        self.assertEqual(out["error"]["code"], "REMOTE_NOT_INSTALLED")
        out = self.g.map_ssh_result("gpu_status", 1, "", "garbage")
        self.assertEqual(out["error"]["code"], "PARSE_ERROR")
        ok = self.g.map_ssh_result("gpu_status", 0, '{"ok": true, "tool": "gpu_status", "run_id": null, "data": {}, "error": null}', "")
        self.assertTrue(ok["ok"])

    def test_map_ssh_result_traceback_not_remote_missing(self):
        traceback_text = (
            "Traceback (most recent call last):\n"
            "FileNotFoundError: [Errno 2] No such file or directory: '/tmp/x'\n"
        )
        out = self.g.map_ssh_result("gpu_status", 1, "", traceback_text)
        self.assertEqual(out["error"]["code"], "PARSE_ERROR")
        out = self.g.map_ssh_result(
            "gpu_status", 1, "", "bash: /home/csn/.local/bin/gpu-runner: No such file or directory"
        )
        self.assertEqual(out["error"]["code"], "REMOTE_NOT_INSTALLED")
        out = self.g.map_ssh_result("gpu_status", 127, "", "command not found")
        self.assertEqual(out["error"]["code"], "REMOTE_NOT_INSTALLED")

    def test_pull_creates_missing_dest_directory(self):
        with tempfile.TemporaryDirectory() as d:
            dest = os.path.join(d, "nested", "leaf")
            calls = []

            def fake(cmd, **kw):
                calls.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, "", "")

            out = self.g.pull("csn@pcdh", "~/.gpu_agent", "r1", dest, run_fn=fake)
            self.assertTrue(out["ok"])
            self.assertTrue(os.path.isdir(dest))
            self.assertEqual(calls[0][-1], str(pathlib.Path(dest).resolve()) + "/")

    def test_local_submit_guard(self):
        for cmd in ["sudo ls", "bash -c 'sudo id'", "cd /a && /usr/bin/sudo x"]:
            self.assertTrue(self.g.contains_privilege_command(cmd))
        self.assertFalse(self.g.contains_privilege_command("python train.py"))

    def test_extract_flag_value(self):
        self.assertEqual(self.g.extract_flag_value(["submit", "--cmd", "python x.py"], "--cmd"), "python x.py")
        self.assertEqual(self.g.extract_flag_value(["submit", "--cmd=python x.py"], "--cmd"), "python x.py")
        self.assertIsNone(self.g.extract_flag_value(["submit"], "--cmd"))

    def test_deploy_sends_source_on_stdin(self):
        calls = {}

        def fake(cmd, **kw):
            calls["cmd"] = cmd
            calls["input"] = kw.get("input")
            return subprocess.CompletedProcess(cmd, 0, '{"ok": true, "tool": "version", "run_id": null, "data": {"version": "0.1.0"}, "error": null}', "")

        out = self.g.deploy("csn@pcdh", "~/.local/bin/gpu-runner", b"#!/usr/bin/env python3\n", run_fn=fake)
        self.assertTrue(out["ok"])
        self.assertEqual(calls["input"], b"#!/usr/bin/env python3\n")
        self.assertIn("chmod +x", calls["cmd"][-1])
        self.assertIn("version", calls["cmd"][-1])

    def test_build_rsync_command(self):
        cmd = self.g.build_rsync_command("csn@pcdh", "~/.gpu_agent", "r1", "/tmp/dest")
        self.assertEqual(cmd[0], "rsync")
        self.assertIn("--partial", cmd)
        self.assertTrue(cmd[-2].endswith("runs/r1/"))
        self.assertEqual(cmd[-1], "/tmp/dest/")
        cmd2 = self.g.build_rsync_command("csn@pcdh", "~/.gpu_agent", "r1", "/tmp/dest", remote_path="/work/best.pth")
        self.assertTrue(cmd2[-2].endswith("/work/best.pth"))

    def test_build_ssh_command_expands_tilde_remote_bin(self):
        cmd = self.g.build_ssh_command("csn@pcdh", "~/.local/bin/gpu-runner", ["submit", "--cmd", "python a b.py"])
        self.assertTrue(cmd[-1].startswith('"$HOME"/'))
        self.assertIn("'python a b.py'", cmd[-1])
        cmd2 = self.g.build_ssh_command("csn@pcdh", "/opt/gpu-runner", ["gpus"])
        self.assertTrue(cmd2[-1].startswith("/opt/gpu-runner "))

    def test_run_remote_tool_skips_root_prefix(self):
        seen = {}

        def fake(cmd, **kw):
            seen["cmd"] = cmd
            return subprocess.CompletedProcess(cmd, 255, "", "ssh: connect to host pcdh port 22: Connection timed out")

        out = self.g.run_remote(
            "csn@pcdh", "~/.local/bin/gpu-runner", ["--root", "/data/gr", "gpus"], run_fn=fake
        )
        self.assertEqual(out["error"]["code"], "SSH_UNREACHABLE")
        self.assertEqual(out["tool"], "gpu_status")
        self.assertTrue(seen["cmd"][-1].startswith('"$HOME"/'))
        self.assertIn("--root /data/gr gpus", seen["cmd"][-1])

    def test_pull_rejects_empty_dest_before_resolving(self):
        for dest in ["", "   "]:
            calls = []

            def fake(cmd, **kw):
                calls.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, "", "")

            out = self.g.pull("csn@pcdh", "~/.gpu_agent", "r1", dest, run_fn=fake)
            self.assertFalse(out["ok"])
            self.assertEqual(out["error"]["code"], "GUARD_DENIED")
            self.assertEqual(calls, [])

    def test_main_guard_blocks_before_ssh(self):
        buf = io.StringIO()
        with patch.object(self.g, "run_remote") as rr, redirect_stdout(buf):
            rc = self.g.main(["submit", "--project", "p", "--cmd", "sudo ls", "--workdir", "/w"])
        rr.assert_not_called()
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(buf.getvalue())["error"]["code"], "GUARD_DENIED")


if __name__ == "__main__":
    unittest.main()
