import os
import unittest
from unittest.mock import patch

from typer.testing import CliRunner

from gpuctl import cli

runner = CliRunner()


class CliTest(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def fake(host, command=None, tty=False, shell=False):
            self.calls.append((host, command, tty))
            return 0

        self.fake = fake

    def invoke(self, args):
        with patch.object(cli, "run_remote", self.fake):
            return runner.invoke(cli.app, args)

    def test_default_host_and_command(self):
        res = self.invoke(["nvidia-smi"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(self.calls, [("csn@pcdh", ["nvidia-smi"], False)])

    def test_host_option_and_flag_safe_args(self):
        res = self.invoke(["--host", "me@gpu", "wc", "-l", "/home/csn/x.file"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(self.calls[-1][0], "me@gpu")
        self.assertEqual(self.calls[-1][1], ["wc", "-l", "/home/csn/x.file"])

    def test_unknown_flags_pass_through(self):
        res = self.invoke(["ls", "-la", "--color=never"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(self.calls[-1][1], ["ls", "-la", "--color=never"])

    def test_remote_help_passes_through(self):
        res = self.invoke(["nvidia-smi", "--help"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(self.calls[-1][1], ["nvidia-smi", "--help"])

    def test_host_env_reads_gpu_host(self):
        with patch.dict(os.environ, {"GPU_HOST": "env@host"}):
            res = self.invoke(["true"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(self.calls[-1][0], "env@host")

    def test_tty_option(self):
        res = self.invoke(["-t", "tmux", "attach", "-t", "run1"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(self.calls[-1], ("csn@pcdh", ["tmux", "attach", "-t", "run1"], True))

    def test_no_command_opens_shell(self):
        res = self.invoke([])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(self.calls[-1], ("csn@pcdh", None, False))

    def test_privilege_command_blocked(self):
        res = self.invoke(["sudo", "ls"])
        self.assertEqual(res.exit_code, 126)
        self.assertEqual(self.calls, [])
        self.assertIn("refusing privilege command", res.output)

    def test_exit_code_propagates(self):
        with patch.object(cli, "run_remote", return_value=42):
            res = runner.invoke(cli.app, ["false"])
        self.assertEqual(res.exit_code, 42)

    def test_version(self):
        res = runner.invoke(cli.app, ["--version"])
        self.assertEqual(res.exit_code, 0)
        self.assertIn(f"gpuctl {cli.__version__}", res.output)


if __name__ == "__main__":
    unittest.main()
