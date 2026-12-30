import subprocess
import unittest

from gpuctl import ssh


class SshCommandTest(unittest.TestCase):
    def test_builds_plain_command(self):
        cmd = ssh.build_ssh_command("csn@pcdh", ["nvidia-smi"])
        self.assertEqual(cmd[0], "ssh")
        self.assertEqual(cmd[-2], "csn@pcdh")
        self.assertEqual(cmd[-1], "nvidia-smi")
        self.assertIn("BatchMode=yes", cmd)
        self.assertIn("ControlMaster=auto", cmd)
        self.assertIn("ControlPersist=10m", cmd)
        cpaths = [o for o in cmd if o.startswith("ControlPath=")]
        self.assertEqual(len(cpaths), 1)
        self.assertFalse(cpaths[0].split("=", 1)[1].startswith("~"))

    def test_preserves_argv_with_spaces_and_flags(self):
        cmd = ssh.build_ssh_command("csn@pcdh", ["wc", "-l", "/home/csn/my file.txt"])
        self.assertEqual(cmd[-1], "wc -l '/home/csn/my file.txt'")
        cmd = ssh.build_ssh_command("csn@pcdh", ["python", "train.py", "--lr", "1e-3"])
        self.assertEqual(cmd[-1], "python train.py --lr 1e-3")

    def test_interactive_has_no_remote_command(self):
        cmd = ssh.build_ssh_command("csn@pcdh", None)
        self.assertEqual(cmd[-1], "csn@pcdh")

    def test_tty_flag(self):
        cmd = ssh.build_ssh_command("csn@pcdh", ["tmux", "attach", "-t", "run1"], tty=True)
        idx = cmd.index("csn@pcdh")
        self.assertEqual(cmd[idx - 1], "-t")

    def test_run_remote_returns_exit_code(self):
        seen = {}

        def fake_run(cmd):
            seen["cmd"] = cmd
            return subprocess.CompletedProcess(cmd, 7)

        rc = ssh.run_remote("csn@pcdh", ["false"], runner=fake_run)
        self.assertEqual(rc, 7)
        self.assertEqual(seen["cmd"][-1], "false")

    def test_shell_mode_joins_raw(self):
        cmd = ssh.build_ssh_command(
            "csn@pcdh", ["source ~/.bashrc && echo $HOME"], shell=True
        )
        self.assertEqual(cmd[-1], "source ~/.bashrc && echo $HOME")
        cmd = ssh.build_ssh_command("csn@pcdh", ["ls", "~"], shell=True)
        self.assertEqual(cmd[-1], "ls ~")


if __name__ == "__main__":
    unittest.main()
