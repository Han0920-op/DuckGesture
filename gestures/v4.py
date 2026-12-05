"""Train a V4 candidate or replay both classifiers on the same day2 recordings."""
import argparse
import json
from pathlib import Path

import numpy as np

from .core import LABELS, VERSION, V4, Predictor, features
from .train import train


def summarize(matrix):
    support = matrix.sum(axis=1)
    correct = matrix.diagonal()
    wave, palm, none = map(LABELS.index, ("wave", "palm_stop", "none"))
    wave_errors = int(matrix[wave, palm])
    false_commands = int(support[none] - correct[none])
    return dict(confusion=matrix.tolist(), accuracy=float(correct.sum() / support.sum()),
                recall=dict(zip(LABELS, correct / support)),
                wave_to_palm_stop=dict(count=wave_errors, rate=wave_errors / int(support[wave])),
                none_to_command=dict(count=false_commands, rate=false_commands / int(support[none])))


def compare(root, v3, v4):
    models = {"V3": Predictor(v3), "V4": Predictor(v4)}
    if models["V3"].version != VERSION or models["V4"].version != V4:
        raise ValueError("Expected a legacy V3 baseline and a V4 candidate")
    matrices = {name: np.zeros((len(LABELS), len(LABELS)), dtype=int) for name in models}
    for path in sorted(Path(root).glob("*/*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if str(data["session"]) != "day2":
                continue
            label = str(data["label"])
            if int(data["version"]) != VERSION or label != path.parent.name or label not in LABELS:
                raise ValueError(f"Incompatible sample: {path}")
            for name, model in models.items():
                prediction, _ = model.predict(features(data["times"], data["points"], model.version))
                matrices[name][LABELS.index(label), LABELS.index(prediction)] += 1
    support = matrices["V3"].sum(axis=1)
    if not support.all():
        raise ValueError("day2 must contain all five classes")
    return dict(session="day2", labels=LABELS, count=int(support.sum()), support=support.tolist(),
                models={name: summarize(matrix) for name, matrix in matrices.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "compare"])
    parser.add_argument("--data", type=Path, default=Path("gesture-data"))
    parser.add_argument("--v4", type=Path, default=Path("gesture-model/v4.npz"))
    parser.add_argument("--v3", type=Path, default=Path("gesture-model/v3.npz"))
    args = parser.parse_args()
    if args.action == "train":
        report = train(args.data, args.v4, test_sessions=["day2"], version=V4)
    else:
        report = compare(args.data, args.v3, args.v4)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
