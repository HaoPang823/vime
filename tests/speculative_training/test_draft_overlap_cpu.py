"""Standalone CPU tests. No Ray, CUDA, or torch installation required."""
import runpy
import sys
import unittest
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


class TestOverlap(unittest.TestCase):
    def setUp(self):
        torch = ModuleType("torch")
        torch.distributed = SimpleNamespace(get_rank=lambda: 0, broadcast_object_list=lambda *a, **kw: None)
        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": torch.distributed}):
            job = runpy.run_path(str(ROOT / "vime/speculative_training/overlap.py"))["DraftJob"]
        self.actor = SimpleNamespace(collect_external_draft_features=lambda *args: {"accepted": 1})
        self.job = job(self.actor, 7, ([], None, "4", None))
        self.trainer = SimpleNamespace(
            draft_version=3, published_draft_version=2,
            train=lambda r: {"trained": 1, "draft_version": 3},
            prepare_publish_snapshot=lambda: {"draft_version": "3", "named_tensors": [("x", 1)]},
        )
        self.job._start = lambda pool, v: pool.submit(self.job._work, self.trainer)

    def test_overlap_and_join(self):
        target, draft = Event(), Event()

        def train(r):
            draft.set()
            self.assertTrue(target.wait(2))
            return {"trained": 1}

        def send():
            target.set()
            self.assertTrue(draft.wait(2))

        self.trainer.train = train
        snapshot, version = self.job.run(send, None, 4)
        self.assertEqual(snapshot["draft_version"], version)
        self.assertEqual(version, "3")
        self.assertIn("join_wait", self.job.report["seconds"])

    def test_invalid_snapshot_aborts_after_target(self):
        self.trainer.prepare_publish_snapshot = lambda: None
        target = Event()
        with self.assertRaisesRegex(RuntimeError, "mismatched"):
            self.job.run(target.set, None, 4)
        self.assertTrue(target.is_set())

    def test_no_new_version(self):
        self.actor.collect_external_draft_features = lambda *args: {"accepted": 0}
        self.trainer.published_draft_version = 3
        self.assertEqual(self.job.run(lambda: None, None, 4), (None, None))
        self.assertNotIn("train", self.job.report["seconds"])

    def test_unpublished_version_survives_empty_collection(self):
        self.actor.collect_external_draft_features = lambda *args: {"accepted": 0}
        self.assertEqual(self.job.run(lambda: None, None, 4)[1], "3")

    def test_setup_failure_does_not_skip_target_collective(self):
        def fail(*args):
            raise ValueError("setup")

        self.job._start = fail
        target = Event()
        with self.assertRaisesRegex(RuntimeError, "setup"):
            self.job.run(target.set, None, 4)
        self.assertTrue(target.is_set())


if __name__ == "__main__":
    unittest.main()
