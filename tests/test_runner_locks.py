import json
import os
import pathlib
import tempfile
import time
import unittest

from tests.loader import load_runner


class LocksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = load_runner()

    def test_acquire_and_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            rd = root / "runs" / "runA"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "running", "pid": os.getpid()}))
            self.assertEqual(self.r.try_acquire_gpu_locks(root, [0, 1], "runA"), [0, 1])
            self.assertEqual(self.r.try_acquire_gpu_locks(root, [1], "runB"), [])
            self.assertTrue((root / "locks" / "gpu_1.lock").exists())

    def test_stale_lock_from_finished_run_is_reclaimed(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            (root / "locks").mkdir()
            (root / "locks" / "gpu_0.lock").write_text(json.dumps({"run_id": "old", "pid": 1, "ts": "x"}))
            rd = root / "runs" / "old"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "succeeded"}))
            self.assertEqual(self.r.try_acquire_gpu_locks(root, [0], "new"), [0])
            self.assertEqual(json.loads((root / "locks" / "gpu_0.lock").read_text())["run_id"], "new")

    def test_lock_without_status_is_reclaimed_when_lock_pid_dead(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            (root / "locks").mkdir()
            (root / "locks" / "gpu_0.lock").write_text(json.dumps({"run_id": "x", "pid": 999999}))
            self.assertEqual(self.r.try_acquire_gpu_locks(root, [0], "new"), [0])
            self.assertEqual(json.loads((root / "locks" / "gpu_0.lock").read_text())["run_id"], "new")

    def test_lock_without_status_is_respected_when_lock_pid_alive(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            (root / "locks").mkdir()
            (root / "locks" / "gpu_0.lock").write_text(json.dumps({"run_id": "x", "pid": os.getpid()}))
            self.assertEqual(self.r.try_acquire_gpu_locks(root, [0], "new"), [])
            self.assertEqual(json.loads((root / "locks" / "gpu_0.lock").read_text())["run_id"], "x")

    def test_lock_missing_or_nonstring_run_id_blocks_until_grace(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            (root / "locks").mkdir()
            lock = root / "locks" / "gpu_0.lock"
            for payload in [{"pid": 1}, {"pid": 1, "run_id": 123}, {"pid": 1, "run_id": ""}]:
                lock.write_text(json.dumps(payload))
                self.assertEqual(self.r.try_acquire_gpu_locks(root, [0], "new"), [])
                self.assertTrue(lock.exists())
            old = time.time() - 60
            os.utime(lock, (old, old))
            self.assertEqual(self.r.try_acquire_gpu_locks(root, [0], "new"), [0])
            self.assertEqual(json.loads(lock.read_text())["run_id"], "new")

    def test_dead_pid_run_is_finished(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d); rd = root / "runs" / "r1"; rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({"state": "running", "pid": 999999}))
            self.assertTrue(self.r.is_run_finished(root, "r1"))

    def test_select_gpus_by_free_memory_and_busy(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            gpus = [{"index": 0, "mem_free_mb": 1000, "util_gpu_pct": 0},
                    {"index": 1, "mem_free_mb": 8000, "util_gpu_pct": 10},
                    {"index": 2, "mem_free_mb": 6000, "util_gpu_pct": 0}]
            self.assertEqual(self.r.select_gpus(gpus, root, None, 1, 4000, "r1"), [1])
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.select_gpus(gpus, root, None, 1, 4000, "r2")
            self.assertEqual(cm.exception.code, "GPU_BUSY")
            self.r.release_gpu_locks(root, [1], run_id="r1")

    def test_explicit_gpu_not_found(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(self.r.RunnerError) as cm:
                self.r.select_gpus([{"index": 0, "mem_free_mb": 9000, "util_gpu_pct": 0}],
                                   pathlib.Path(d), [5], 1, 1000, "r1")
            self.assertEqual(cm.exception.code, "NOT_FOUND")
