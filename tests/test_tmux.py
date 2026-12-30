import subprocess
import unittest
from unittest.mock import patch

from typer.testing import CliRunner

from gpuctl import cli, tmux

runner = CliRunner()


def cp(cmd, rc=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(cmd, rc, stdout, stderr)


class TmuxUnitTest(unittest.TestCase):
    def test_wrapper_line_tees_and_records_pipestatus(self):
        line = tmux.build_wrapper_line(["wc", "-l", "/tmp/a b.file"], "/tmp/o", "/tmp/r")
        self.assertIn("wc -l '/tmp/a b.file'", line)
        self.assertIn("> /tmp/o 2>&1", line)
        self.assertNotIn("|", line)
        self.assertIn("> /tmp/r", line)
        self.assertNotIn("\n", line)

    def test_wrapper_shell_mode_raw(self):
        line = tmux.build_wrapper_line(
            ["source ~/.bashrc && echo $HOME"], "/tmp/o", "/tmp/r", shell=True
        )
        self.assertIn("source ~/.bashrc && echo $HOME", line)
        self.assertNotIn("'source", line)

    def test_ensure_session_creates_when_missing(self):
        calls = []

        def fake(cmd, **kw):
            remote = cmd[-1]
            calls.append(remote)
            if "has-session" in remote:
                return cp(cmd, rc=1, stderr="no server")
            return cp(cmd, rc=0)

        tmux.ensure_session("csn@pcdh", "work", runner=fake)
        self.assertEqual(len(calls), 2)
        self.assertIn("has-session -t =work", calls[0])
        self.assertIn("new-session -d -s work bash", calls[1])

    def test_ensure_session_error_raises(self):
        def fake(cmd, **kw):
            return cp(cmd, rc=1, stderr="boom")

        with self.assertRaises(tmux.TmuxError):
            tmux.ensure_session("csn@pcdh", "work", runner=fake)

    def test_run_in_tmux_polls_until_rc_then_reads_output(self):
        sent = []
        state = {"rc_polls": 0}

        def fake(cmd, **kw):
            remote = cmd[-1]
            if "has-session" in remote:
                return cp(cmd, rc=0)
            if "send-keys" in remote:
                sent.append(remote)
                return cp(cmd, rc=0)
            if remote.startswith("cat /tmp/gpuctl_"):
                if remote.endswith(".rc"):
                    state["rc_polls"] += 1
                    if state["rc_polls"] < 2:
                        return cp(cmd, rc=1)
                    return cp(cmd, rc=0, stdout="0\n")
                return cp(cmd, rc=0, stdout="hello\n")
            return cp(cmd, rc=0)

        rc, out = tmux.run_in_tmux(
            "csn@pcdh", "work", ["bash", "-lc", "echo hello"], runner=fake, sleep=lambda _: None
        )
        self.assertEqual(rc, 0)
        self.assertEqual(out, "hello\n")
        self.assertTrue(any("send-keys -t work -l" in s for s in sent))
        self.assertTrue(any("echo hello" in s for s in sent))
        self.assertTrue(any("send-keys -t work Enter" in s for s in sent))

    def test_run_in_tmux_timeout(self):
        ticks = iter([0.0, 0.0, 2.0, 2.0, 2.0])

        def fake(cmd, **kw):
            remote = cmd[-1]
            if "has-session" in remote:
                return cp(cmd, rc=0)
            if "send-keys" in remote:
                return cp(cmd, rc=0)
            if remote.endswith(".rc"):
                return cp(cmd, rc=1)
            return cp(cmd, rc=0)

        with self.assertRaises(tmux.TmuxTimeout):
            tmux.run_in_tmux(
                "csn@pcdh",
                "work",
                ["sleep", "10"],
                timeout=1.0,
                runner=fake,
                sleep=lambda _: None,
                clock=lambda: next(ticks, 2.0),
            )


class CliTmuxTest(unittest.TestCase):
    def test_cli_tmux_dispatches_to_run_in_tmux(self):
        seen = {}

        def fake(host, session, command, timeout=0.0, shell=False):
            seen.update(host=host, session=session, command=command, timeout=timeout, shell=shell)
            return 0, "out\n"

        with patch.object(cli, "run_in_tmux", fake):
            res = runner.invoke(cli.app, ["--tmux", "work", "--timeout", "5", "pwd"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.output, "out\n")
        self.assertEqual(seen["session"], "work")
        self.assertEqual(seen["command"], ["pwd"])
        self.assertEqual(seen["timeout"], 5.0)

    def test_cli_shell_flag_passthrough(self):
        seen = {}

        def fake(host, session, command, timeout=0.0, shell=False):
            seen.update(command=command, shell=shell)
            return 0, "ok\n"

        with patch.object(cli, "run_in_tmux", fake):
            res = runner.invoke(cli.app, ["--tmux", "work", "-s", "source ~/.bashrc"])
        self.assertEqual(res.exit_code, 0)
        self.assertTrue(seen["shell"])
        self.assertEqual(seen["command"], ["source ~/.bashrc"])

        with patch.object(cli, "run_remote", return_value=0) as rr:
            res = runner.invoke(cli.app, ["-s", "echo $HOME"])
        self.assertEqual(res.exit_code, 0)
        self.assertTrue(rr.call_args.kwargs["shell"])

    def test_cli_tmux_without_command_attaches(self):
        seen = {}

        def fake(host, session):
            seen.update(host=host, session=session)
            return 0

        with patch.object(cli, "attach_session", fake):
            res = runner.invoke(cli.app, ["-T", "work"])
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(seen["session"], "work")

    def test_cli_tmux_guard_and_exit_code(self):
        with patch.object(cli, "run_in_tmux") as fake:
            res = runner.invoke(cli.app, ["--tmux", "work", "sudo", "ls"])
        self.assertEqual(res.exit_code, 126)
        fake.assert_not_called()

        with patch.object(cli, "run_in_tmux", return_value=(3, "")):
            res = runner.invoke(cli.app, ["--tmux", "work", "false"])
        self.assertEqual(res.exit_code, 3)


if __name__ == "__main__":
    unittest.main()
