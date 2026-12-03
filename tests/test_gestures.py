"""Synthetic landmark fixtures only; these tests measure software behaviour."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from gestures.core import DURATION, LABELS, Gate, Predictor, features, save_sample
from gestures.train import train


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.times = np.linspace(0, DURATION, 31)
        self.points = np.random.default_rng(4).normal(size=(31, 21, 3))

    def test_window(self):
        x = features(self.times, self.points)
        self.assertEqual(x.shape, (24 * 87,))
        np.testing.assert_allclose(x, features(self.times+12, self.points+3), atol=1e-10)
        for times, points in [(self.times[:4], self.points[:4]),
                              (self.times[::10], self.points[::10]),
                              (self.times, self.points * 0)]:
            with self.assertRaises(ValueError):
                features(times, points)

    def test_gate(self):
        gate = Gate()
        for t in (0., .3):
            self.assertIsNone(gate.update("wave", .6, t))
        self.assertIsNone(gate.update("wave", .9, .4))
        self.assertEqual(gate.update("wave", .9, .65)["event"], "greet")
        self.assertIsNone(gate.update("wave", .99, 1.5))
        gate.update("none", 1., 1.6)
        gate.update("none", 1., 2.1)
        gate.update("wave", .9, 2.2)
        self.assertEqual(gate.update("wave", .9, 2.5)["event"], "greet")

    def test_subject_split_export_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "export.npz"
            for subject in ("fixture-a", "fixture-b"):
                for i, label in enumerate(LABELS):
                    points = self.points.copy()
                    points[:, 8, 1] += i*self.times
                    save_sample(root, subject, "session-" + subject, label, self.times, points)
            with self.assertRaises(ValueError):
                train(root, dest, ["unknown"])
            with self.assertRaises(ValueError):
                train(root, dest, ["fixture-a", "fixture-b"])
            result = train(root, dest, ["fixture-b"])
            self.assertEqual(result["train_subjects"], ["fixture-a"])
            self.assertEqual(result["test_subjects"], ["fixture-b"])
            self.assertEqual(result["train_count"], 5)
            self.assertEqual(np.sum(result["confusion"]), 5)
            session_result = train(root, dest, test_sessions=["session-fixture-b"])
            self.assertEqual(session_result["split_by"], "session")
            self.assertEqual(session_result["test_count"], 5)
            label, score = Predictor(dest).predict(features(self.times, self.points))
            self.assertIn(label, LABELS)
            self.assertTrue(0 <= score <= 1)
