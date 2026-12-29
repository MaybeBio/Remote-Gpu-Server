import argparse
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from tests.loader import load_runner


class RunnerLogsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_runner()

    def test_tail_lines_offset(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "out.log"; p.write_text("a\nb\n")
            first = self.r.tail_lines(p, 100)
            self.assertEqual(first["lines"], ["a", "b"]); self.assertEqual(first["offset"], 4)
            with p.open("a") as f: f.write("c\n")
            second = self.r.tail_lines(p, 100, offset=first["offset"])
            self.assertEqual(second["lines"], ["c"]); self.assertEqual(second["offset"], 6)

    def test_tail_lines_tail(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "out.log"; p.write_text("1\n2\n3\n")
            self.assertEqual(self.r.tail_lines(p, 2)["lines"], ["2", "3"])

    def test_parse_metrics_lines_keeps_raw(self):
        out = self.r.parse_metrics_lines(['{"loss": 0.5}', "not json"])
        self.assertEqual(out, [{"loss": 0.5}, {"raw": "not json"}])

    def test_cmd_logs_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "succeeded"}))
            (rd / "meta.json").write_text(json.dumps({"gpu_ids": []}))
            (rd / "metrics.jsonl").write_text('{"loss": 0.1}\n')
            out = self.r.cmd_logs(argparse.Namespace(run_id="r1", stream="stdout", metrics=True,
                                                     lines=10, offset=None, tmux_session=None), root)
            self.assertEqual(out["data"]["metrics"], [{"loss": 0.1}])

    def test_cmd_logs_tmux_is_read_only(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(self.r, "run_command") as rc:
                rc.return_value.returncode = 0
                rc.return_value.stdout = "last line\n"
                out = self.r.cmd_logs(argparse.Namespace(run_id="", stream="pane", metrics=False,
                                                         lines=5, offset=None, tmux_session="train"), pathlib.Path(d))
            self.assertEqual(out["data"]["lines"], ["last line"])
            self.assertEqual(rc.call_args[0][0][:3], ["tmux", "capture-pane", "-p"])

    def test_capture_tmux_pane_raises_on_nonzero_returncode(self):
        with patch.object(self.r, "run_command") as rc:
            rc.return_value.returncode = 1
            rc.return_value.stdout = ""
            rc.return_value.stderr = "can't find session: nosuch"
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.capture_tmux_pane("nosuch", 5)
        self.assertEqual(cm.exception.code, "NOT_FOUND")
        self.assertIn("can't find session: nosuch", cm.exception.message)


if __name__ == "__main__":
    unittest.main()
