import os
from pathlib import Path

import numpy as np
from .core import LABELS, V4, VERSION, Predictor, features


def train(root, destination, test_subjects=None, test_sessions=None, *, version=VERSION):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.preprocessing import StandardScaler

    if version == V4 and Path(destination).exists():
        raise FileExistsError(f"Model already exists: {destination}")
    rows, targets, subjects, sessions = [], [], [], []
    for path in sorted(Path(root).glob("*/*.npz")):
        with np.load(path, allow_pickle=False) as data:
            label = str(data["label"])
            if int(data["version"]) != VERSION or label != path.parent.name:
                raise ValueError(f"Incompatible sample: {path}")
            rows.append(features(data["times"], data["points"], version))
            targets.append(LABELS.index(label))
            subjects.append(str(data["subject"]))
            sessions.append(str(data["session"]))
    if bool(test_subjects) == bool(test_sessions):
        raise ValueError("Choose either held-out subjects or held-out sessions")
    groups = subjects if test_subjects else sessions
    held_out = test_subjects or test_sessions
    if not rows or set(held_out) - set(groups):
        raise ValueError("Collect samples for every specified test group first")
    x, y = np.array(rows), np.array(targets)
    test = np.isin(groups, held_out)
    for mask in (test, ~test):
        if set(y[mask]) != set(range(len(LABELS))):
            raise ValueError("Both data splits need all five classes")
    scaler = StandardScaler().fit(x[~test])
    model = LogisticRegression(class_weight="balanced", max_iter=2000)
    model.fit(scaler.transform(x[~test]), y[~test])
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez(tmp, version=version, labels=LABELS, mean=scaler.mean_, scale=scaler.scale_,
                 w=model.coef_, b=model.intercept_)
        exported = Predictor(tmp)
        predicted = [LABELS.index(exported.predict(row)[0]) for row in x[test]]
        np.testing.assert_array_equal(predicted, model.predict(scaler.transform(x[test])))
        report = dict(split_by="subject" if test_subjects else "session", held_out=held_out,
                      train_subjects=sorted(set(np.array(subjects)[~test])),
                      test_subjects=sorted(set(np.array(subjects)[test])), train_count=int(sum(~test)),
                      test_count=int(sum(test)), labels=LABELS,
                      confusion=confusion_matrix(y[test], predicted).tolist(),
                      metrics=classification_report(y[test], predicted, target_names=LABELS,
                                                    output_dict=True, zero_division=0))
        if version == V4:
            os.link(tmp, path)  # Atomically publish only to a new filename.
        else:
            tmp.replace(path)
        return report
    finally:
        tmp.unlink(missing_ok=True)
