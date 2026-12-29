import argparse
import io
import json
import pathlib
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from tests.loader import load_runner


class BaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_runner()

    def test_envelope_shape(self):
        self.assertEqual(
            self.r.envelope("gpu_status", {"x": 1}, run_id="r1"),
            {"ok": True, "tool": "gpu_status", "run_id": "r1", "data": {"x": 1}, "error": None},
        )
        err = self.r.error_envelope("gpu_status", "NOT_FOUND", "missing", run_id="r1")
        self.assertFalse(err["ok"])
        self.assertEqual(err["error"]["code"], "NOT_FOUND")

    def test_privilege_tokens_detected(self):
        for cmd in ["sudo apt update", "cd /a && sudo ls", "bash -c 'sudo id'",
                    "/usr/bin/sudo -n true", "su - root", "doas ls", "pkexec id"]:
            self.assertTrue(self.r.contains_privilege_command(cmd), cmd)
        self.assertFalse(self.r.contains_privilege_command("python train.py --lr 1e-3"))

    def test_root_refused(self):
        with self.assertRaises(self.r.RunnerError) as cm:
            self.r.ensure_not_root(0)
        self.assertEqual(cm.exception.code, "GUARD_DENIED")
        self.assertIsNone(self.r.ensure_not_root(1000))

    def test_validate_workdir(self):
        with self.assertRaises(self.r.RunnerError):
            self.r.validate_workdir("relative/path")
        with self.assertRaises(self.r.RunnerError):
            self.r.validate_workdir("/")
        self.assertEqual(str(self.r.validate_workdir("/home/csn/proj")), "/home/csn/proj")

    def test_root_main_emits_guard_denied(self):
        buf = io.StringIO()
        with patch.object(self.r.os, "geteuid", return_value=0), redirect_stdout(buf):
            rc = self.r.main(["version"])
        out = json.loads(buf.getvalue())
        self.assertEqual(rc, 1)
        self.assertEqual(out["error"]["code"], "GUARD_DENIED")

    def test_main_no_command_emits_bad_request(self):
        buf = io.StringIO()
        with patch.object(self.r.os, "geteuid", return_value=1000), redirect_stdout(buf):
            rc = self.r.main([])
        out = json.loads(buf.getvalue())
        self.assertEqual(rc, 1)
        self.assertFalse(out["ok"])
        self.assertEqual(out["tool"], "gpu_runner")
        self.assertEqual(out["error"]["code"], "BAD_REQUEST")

    def test_atomic_write_and_read(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "x.json"
            self.r.atomic_write_json(p, {"a": 1})
            self.assertEqual(self.r.read_json(p), {"a": 1})
            self.assertIsNone(self.r.read_json(p.parent / "missing.json"))


if __name__ == "__main__":
    unittest.main()
