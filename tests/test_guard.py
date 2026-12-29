import unittest

from gpuctl.guard import contains_privilege_command


class GuardTest(unittest.TestCase):
    def test_blocks_privilege_commands(self):
        cases = [
            ["sudo", "ls"],
            ["sudo", "-n", "true"],
            ["/usr/bin/sudo", "id"],
            ["bash", "-c", "sudo id"],
            ["cd", "/a", "&&", "sudo", "ls"],
            ["su", "-"],
            ["su", "-", "root"],
            ["doas", "ls"],
            ["pkexec", "id"],
            ["SUDO", "ls"],
        ]
        for argv in cases:
            self.assertTrue(contains_privilege_command(argv), argv)

    def test_allows_normal_commands(self):
        cases = [
            ["nvidia-smi"],
            ["wc", "-l", "/home/csn/x.file"],
            ["python", "train.py", "--lr", "1e-3"],
            ["tmux", "new", "-d", "-s", "run1", "python train.py"],
            ["cat", "/home/csn/project/notes.md"],
            [],
        ]
        for argv in cases:
            self.assertFalse(contains_privilege_command(argv), argv)

    def test_token_match_errs_on_the_side_of_rejection(self):
        # A grep pattern that happens to be "sudo" is rejected by design.
        self.assertTrue(contains_privilege_command(["grep", "sudo", "notes.md"]))


if __name__ == "__main__":
    unittest.main()
