from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from gestures.core import LABELS, Predictor, V4, features, save_sample
from gestures.train import train
from gestures.v4 import compare
from gestures.analyze_motion import motion


class V4Tests(unittest.TestCase):
    def test_single_appended_value(self):
        t = np.linspace(0, 1.2, 31)
        p = np.zeros((31, 21, 3))
        p[:, 9, 1] = 2
        p[:, :, 0] += t[:, None]
        old, new = features(t, p), features(t, p, V4)
        self.assertEqual(new.shape, (2089,))
        np.testing.assert_array_equal(old, new[:-1])
        self.assertAlmostEqual(new[-1], .6)
        self.assertEqual(new[-1], motion(t, p, .1)["horizontal_range"])

    def test_versions_and_paired_evaluation(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            t = np.linspace(0, 1.2, 25)
            for session in ("day1", "day2"):
                for i, label in enumerate(LABELS):
                    p = np.random.default_rng(i).normal(size=(25, 21, 3))
                    save_sample(root, "fixture", session, label, t, p)
            old, new = root/"old.npz", root/"candidate.npz"
            train(root, old, test_sessions=["day2"])
            train(root, new, test_sessions=["day2"], version=V4)
            shipped = Path(__file__).resolve().parents[1]/"gesture-model"/"v2.npz"
            for path, width in [(shipped, 2088), (old, 2088), (new, 2089)]:
                model = Predictor(path)
                x = features(t, p, model.version)
                self.assertEqual(len(x), width)
                self.assertIn(model.predict(x)[0], LABELS)
            report = compare(root, old, new)
            self.assertEqual(report["support"], [1]*5)
            for metrics in report["models"].values():
                self.assertEqual(np.shape(metrics["confusion"]), (5, 5))
            with self.assertRaises(FileExistsError):
                train(root, old, test_sessions=["day2"], version=V4)
