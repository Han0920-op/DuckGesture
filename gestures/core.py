"""DuckGesture phase two. All coordinates are in image-width units."""
from pathlib import Path
import uuid

import numpy as np

LABELS = ("beckon", "wave", "palm_stop", "thumb_up", "none")
EVENTS = ("approach", "greet", "stop", "praise")
DURATION = 1.2
STEPS = 24
MAX_GAP = 0.25
VERSION = 1


V4 = 4


def sampled_hand(times, points):
    times = np.asarray(times, dtype=float)
    points = np.asarray(points, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or points.shape != (len(times), 21, 3)
            or not np.isfinite(times).all() or not np.isfinite(points).all()):
        raise ValueError("Invalid landmark sequence")
    gaps = np.diff(times)
    start = times[-1] - DURATION
    if start < times[0] - 1e-6 or np.any(gaps <= 0) or np.max(gaps) > MAX_GAP:
        raise ValueError("Incomplete or discontinuous time window")
    grid = np.linspace(start, times[-1], STEPS)
    flat = points.reshape(len(times), 63)
    hand = np.stack([np.interp(grid, times, column) for column in flat.T], axis=1)
    hand = hand.reshape(STEPS, 21, 3)
    return hand


def normalized_center(hand, scale):
    return hand[:, [0, 5, 9, 13, 17], :2].mean(axis=1) / scale


def horizontal_range(center):
    return np.ptp(center[:, 0])


def features(times, points, version=VERSION):
    hand = sampled_hand(times, points)
    palm = hand[:, [0, 5, 9, 13, 17]].mean(axis=1)
    scale = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=1)
    if np.min(scale) < 1e-6:
        raise ValueError("Degenerate palm")
    pose = (hand - hand[:, :1]) / scale[:, None, None]
    joints = np.array([[i, i+1, i+2] for base in (1, 5, 9, 13, 17)
                       for i in (base, base+1)])
    a = pose[:, joints[:, 0]] - pose[:, joints[:, 1]]
    b = pose[:, joints[:, 2]] - pose[:, joints[:, 1]]
    denom = np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2)
    angles = np.arccos(np.clip((a*b).sum(axis=2) / np.maximum(denom, 1e-8), -1, 1))
    travel = (palm[:, :2] - palm[0, :2]) / np.median(scale)
    motion = np.column_stack([angles, travel])
    original = np.column_stack([pose.reshape(STEPS, -1), motion,
                            np.diff(motion, axis=0, prepend=motion[:1])]).ravel()
    if version == VERSION:
        return original
    if version == V4:
        return np.append(original, horizontal_range(normalized_center(hand, np.median(scale))))
    raise ValueError(f"Unknown feature version {version}")


def save_sample(root, subject, session, label, times, points):
    features(times, points)
    if label not in LABELS or not subject.strip() or not session.strip():
        raise ValueError("Missing label, subject or session")
    folder = Path(root) / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (uuid.uuid4().hex + ".npz")
    tmp = path.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.savez_compressed(f, version=VERSION, subject=subject, session=session,
                            label=label, times=times, points=points)
    tmp.replace(path)
    return path


class Gate:
    def __init__(self, threshold=0.8, hold=0.18, release=0.4):
        self.threshold, self.hold, self.release = threshold, hold, release
        self.candidate = self.latched = None
        self.since = 0.

    def update(self, label, confidence, now):
        active = label if label in EVENTS_BY_LABEL and confidence >= self.threshold else None
        if active != self.candidate:
            self.candidate, self.since = active, now
        elapsed = now - self.since
        if active is None and elapsed >= self.release:
            self.latched = None
        if active and active != self.latched and elapsed >= self.hold:
            self.latched = active
            return dict(gesture=active, event=EVENTS_BY_LABEL[active],
                        confidence=float(confidence), monotonic_seconds=now)
        return None


EVENTS_BY_LABEL = dict(zip(LABELS, EVENTS))


class Predictor:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.version = int(data["version"])
            if self.version not in (VERSION, V4) or tuple(data["labels"]) != LABELS:
                raise ValueError("Incompatible gesture model")
            self.mean, self.scale, self.w, self.b = (data[k] for k in ("mean","scale","w","b"))

        width = 2089 if self.version == V4 else 2088
        if (self.mean.shape != (width,) or self.scale.shape != (width,)
                or self.w.shape != (len(LABELS), width) or self.b.shape != (len(LABELS),)):
            raise ValueError("Model dimensions do not match feature version")

    def predict(self, x):
        scores = self.w @ ((x - self.mean) / self.scale) + self.b
        probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        i = int(probs.argmax())
        return LABELS[i], float(probs[i])
