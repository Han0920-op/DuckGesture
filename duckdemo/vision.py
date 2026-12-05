from collections import deque
from dataclasses import dataclass
import time

import cv2
from gestures.core import DURATION, MAX_GAP, Predictor, features


@dataclass
class Observation:
    frame: object
    label: str
    confidence: float
    status: str
    timestamp: float
    fps: float


def observations(device, model, stopped):
    import mediapipe as mp

    predictor = Predictor(model)
    camera = cv2.VideoCapture(device)
    history = deque()
    previous_side = None
    last = None
    fps = 0.
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {device}. Check permissions or --device.")
        with mp.solutions.hands.Hands(max_num_hands=1) as hands:
            while not stopped.is_set():
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera disconnected or frame unavailable.")
                now = time.monotonic()
                if last is not None:
                    fps = .85*fps + .15/max(.001, now-last) if fps else 1/max(.001, now-last)
                frame = cv2.flip(frame, 1)
                result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                side = result.multi_handedness[0].classification[0].label if result.multi_handedness else None
                if not side or side != previous_side or (last and now-last > MAX_GAP):
                    history.clear()
                previous_side, last = side, now
                label, score, status = "none", 0., "NO HAND"
                if side:
                    hand = result.multi_hand_landmarks[0]
                    mp.solutions.drawing_utils.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
                    aspect = frame.shape[0]/frame.shape[1]
                    history.append((now, [[p.x, p.y*aspect, p.z] for p in hand.landmark]))
                    while len(history) > 2 and history[1][0] <= now-DURATION:
                        history.popleft()
                    status = "COLLECTING"
                    if now-history[0][0] >= DURATION:
                        try:
                            x = features(*zip(*history), version=predictor.version)
                        except ValueError:
                            status = "TRACKING LOST"
                        else:
                            label, score = predictor.predict(x)
                            status = "TRACKING"
                yield Observation(frame, label, score, status, now, fps)
    finally:
        camera.release()
