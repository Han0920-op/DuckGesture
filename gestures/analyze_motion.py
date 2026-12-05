"""Read-only exploratory analysis of wave and palm_stop recordings."""
import argparse
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import DURATION, STEPS, VERSION, Predictor, features

CLASSES = ("wave", "palm_stop")
METRICS = {
    "horizontal_range": "Horizontal range (palm lengths)",
    "path_length": "2D path length (palm lengths)",
    "mean_speed": "Mean speed (palm lengths/s)",
    "reversals": "Horizontal direction reversals",
    "orientation_span": "Palm normal angular span (degrees)",
}


def reversal_count(x, threshold):
    """Count turns confirmed by an excursion from the latest extreme."""
    low = high = x[0]
    direction = count = 0
    for value in x[1:]:
        low = min(low, value)
        high = max(high, value)
        if direction <= 0 and value - low >= threshold:
            count += int(direction == -1)
            direction, high = 1, value
        elif direction >= 0 and high - value >= threshold:
            count += int(direction == 1)
            direction, low = -1, value
    return count


def motion(times, points, threshold):
    grid = np.linspace(times[-1] - DURATION, times[-1], STEPS)
    flat = points.reshape(len(times), 63)
    hand = np.stack([np.interp(grid, times, c) for c in flat.T], axis=1).reshape(-1, 21, 3)
    scale = np.median(np.linalg.norm(hand[:, 9] - hand[:, 0], axis=1))
    center = hand[:, [0, 5, 9, 13, 17], :2].mean(axis=1) / scale
    distance = np.linalg.norm(np.diff(center, axis=0), axis=1).sum()
    normal = np.cross(hand[:, 5] - hand[:, 0], hand[:, 17] - hand[:, 0])
    length = np.linalg.norm(normal, axis=1)
    valid = length > scale**2 * 1e-5
    normal = normal[valid] / length[valid, None]
    span = np.nan
    if len(normal) >= 2:
        span = np.degrees(np.arccos(np.clip((normal @ normal.T).min(), -1, 1)))
    return dict(horizontal_range=np.ptp(center[:, 0]), path_length=distance,
                mean_speed=distance / DURATION, reversals=reversal_count(center[:, 0], threshold),
                orientation_span=span)


def read_samples(root, predictor, threshold):
    rows = []
    for label in CLASSES:
        for path in sorted((root / label).glob("*.npz")):
            try:
                with np.load(path, allow_pickle=False) as data:
                    if int(data["version"]) != VERSION or str(data["label"]) != label:
                        raise ValueError("sample version or label mismatch")
                    times, points = data["times"], data["points"]
                    vector = features(times, points)
                    session = str(data["session"])
                    if not session.strip():
                        raise ValueError("empty session")
                    row = dict(file=path.relative_to(root).as_posix(), subject=str(data["subject"]),
                               session=session, split="validation" if session == "day2" else "train",
                               label=label, **motion(times, points, threshold))
                    if predictor is not None:
                        row["prediction"], row["confidence"] = predictor.predict(vector)
                    rows.append(row)
            except (ValueError, OSError, KeyError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
    if not rows:
        raise ValueError(f"No wave or palm_stop NPZ samples under {root}")
    return pd.DataFrame(rows)


def report(frame, out):
    out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(out / "samples.csv", index=False, encoding="utf-8-sig")
    long = frame.melt(id_vars=["split", "session", "label"], value_vars=list(METRICS),
                      var_name="metric")
    for name, keys in [("sessions", ["split", "session"]), ("splits", ["split"])]:
        stats = long.groupby(keys + ["label", "metric"]).value.agg(
            ["size", "count", "mean", "std", "min", "median", "max"])
        stats.to_csv(out / f"{name}.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, (metric, title) in zip(axes.flat, METRICS.items()):
        for i, (split, label) in enumerate((s, c) for s in ("train", "validation") for c in CLASSES):
            values = frame.loc[(frame.split == split) & (frame.label == label), metric].dropna()
            if len(values):
                ax.boxplot(values, positions=[i], widths=.45, showfliers=False)
                ax.scatter(i + np.linspace(-.14, .14, len(values)), values, s=12,
                           alpha=.6, color=("#087f8c", "#b04b28")[i % 2])
        ax.set_xticks(range(4), ["train\nwave", "train\nstop", "day2\nwave", "day2\nstop"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
    axes.flat[-1].set_visible(False)
    fig.savefig(out / "distributions.png", dpi=160)
    plt.close(fig)
    if "prediction" in frame:
        val = frame[frame.split == "validation"]
        errors = val[val.label != val.prediction].sort_values(
            ["label", "prediction", "confidence", "file"], ascending=[True, True, False, True])
        errors.to_csv(out / "day2_errors.csv", index=False, encoding="utf-8-sig")
        examples = errors.groupby(["label", "prediction"]).head(3)
        examples.to_csv(out / "examples.csv", index=False, encoding="utf-8-sig")
    print(frame.groupby(["split", "session", "label"]).size().to_string())
    print(f"Reports: {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("gesture-data"))
    parser.add_argument("--model", type=Path, default=Path("gesture-model/v3.npz"))
    parser.add_argument("--out", type=Path, default=None, help="New report directory")
    parser.add_argument("--reversal-threshold", type=float, default=.10, help="Palm lengths")
    args = parser.parse_args()
    if not np.isfinite(args.reversal_threshold) or args.reversal_threshold <= 0:
        parser.error("--reversal-threshold must be positive and finite")
    predictor = None
    if args.model.is_file():
        predictor = Predictor(args.model)
    else:
        print(f"Model unavailable: {args.model}. Motion statistics only.")
    try:
        frame = read_samples(args.data, predictor, args.reversal_threshold)
        report(frame, args.out or Path("analysis-reports") / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
