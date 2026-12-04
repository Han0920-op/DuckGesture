import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from threading import Event

import numpy as np
from duckdemo.__main__ import V2
from duckdemo.display import render, stage
from duckdemo.interaction import Interaction, VirtualDuck
from duckdemo.vision import Observation, observations
from gestures.core import LABELS


class DemoTests(unittest.TestCase):
    def test_decision_and_execution(self):
        duck = VirtualDuck()
        control = Interaction(duck,.8)
        for i,(label,action) in enumerate(zip(LABELS, ("approach","greet","stop","praise"))):
            start = i*3
            self.assertIsNone(control.observe(label,.4,start))
            self.assertIsNone(control.observe(label,.95,start+.1))
            self.assertEqual(control.observe(label,.95,start+.4)["event"],action)
            self.assertIsNone(control.observe(label,.95,start+.6))
            pose = duck.pose(start+.9)
            self.assertEqual(pose["action"],action)
            if action == "approach":
                self.assertGreater(pose["depth"],0)
            if action == "greet":
                self.assertGreater(pose["wing"],0)
            if action == "praise":
                self.assertGreater(pose["hearts"],0)
        self.assertEqual(duck.pose(20)["action"],"idle")

    def test_stop_freezes_approach_and_render(self):
        duck = VirtualDuck()
        duck.execute("approach",0)
        duck.execute("stop",.6)
        base = stage()
        obs = Observation(None,"palm_stop",.93,"SIMULATED",0,0)
        def panel(t):
            return render(base,obs,duck.pose(t),["stop"],"V2",True)
        np.testing.assert_array_equal(panel(.7),panel(4))
        duck.execute("praise",5)
        self.assertFalse(np.array_equal(panel(5.3),panel(5.8)))

    def test_v2_vision_with_simulated_landmarks(self):
        # Fake camera and geometry, real feature extraction and repository V2.
        pts = [SimpleNamespace(x=.2+i*.012,y=.4+i*.01,z=.01*i) for i in range(21)]
        fake = Mock()
        fake.process.return_value = SimpleNamespace(
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Left")])],
            multi_hand_landmarks=[SimpleNamespace(landmark=pts)])
        camera = Mock()
        camera.read.return_value = True,np.zeros((120,160,3),np.uint8)
        with patch("cv2.VideoCapture",return_value=camera), patch(
                "mediapipe.solutions.hands.Hands") as hands, patch(
                "mediapipe.solutions.drawing_utils.draw_landmarks"), patch(
                "duckdemo.vision.time",SimpleNamespace(monotonic=iter(np.arange(20)*.1).__next__)):
            hands.return_value.__enter__.return_value = fake
            stream = observations(0,V2,Event())
            snapshots = [next(stream) for _ in range(16)]
            stream.close()
        self.assertEqual(snapshots[0].status,"COLLECTING")
        self.assertEqual(snapshots[-1].status,"TRACKING")
        self.assertIn(snapshots[-1].label,LABELS)
        self.assertTrue(0 < snapshots[-1].confidence <= 1)
        camera.release.assert_called_once()
