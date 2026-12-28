"""Paired image resampling, preserving the same test rows across models and seeds."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata


def interval(labels, scores, draws=4000):
    """Population is the observed class mixture. Last column is the comparator."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if not len(pos) or not len(neg):
        raise ValueError("Both classes required")
    rng = np.random.default_rng(42)
    diffs = []
    for start in range(0, draws, 50):
        n = min(50, draws - start)
        sample = np.concatenate(
            [a[rng.integers(len(a), size=(n, len(a)))] for a in (pos, neg)], 1
        )
        ranks = rankdata(sample, axis=1)
        auc = (ranks[:, : len(pos)].sum(1) - len(pos) * (len(pos) + 1) / 2) / (
            len(pos) * len(neg)
        )
        diffs.extend(auc[:, :-1].mean(1) - auc[:, -1])
    return np.quantile(diffs, [0.025, 0.975]).tolist()


def bins(y, p):
    bucket = np.minimum((p * 10).astype(int), 9)
    return [
        [
            int(k),
            int((bucket == k).sum()),
            float(p[bucket == k].mean()),
            float(y[bucket == k].mean()),
        ]
        for k in np.unique(bucket)
    ]


def read(path):
    return json.loads(path.read_text())


def summarize(folder, draws=4000):
    cfg = read(folder / "run.json")["config"]
    summary = []
    curves = {}
    for directory in sorted(p.parent for p in folder.glob("*/audit.json")):
        idx = read(directory / "audit.json")["kept"][2]
        base = read(directory / "baseline.json")
        target = None
        for arch in cfg["architectures"]:
            rows = []
            scores = []
            for seed in cfg["seeds"]:
                file = directory / f"{arch}-{seed}"
                report = read(file.with_suffix(".json"))
                indices, y, p, q = np.loadtxt(
                    file.with_suffix(".csv"), delimiter=",", skiprows=1
                ).T
                if target is None:
                    target = y
                np.testing.assert_array_equal(target, y)
                np.testing.assert_array_equal(idx, indices)
                for key, col in [("brier", p), ("calibrated_brier", q)]:
                    np.testing.assert_allclose(
                        report[key], np.mean((col - y) ** 2), atol=1e-9
                    )
                scores.append(p)
                curves[directory.name + "/" + file.name] = dict(
                    raw=bins(y, p), calibrated=bins(y, q)
                )
                rows.append(
                    [
                        report["cnn"]["auc"],
                        report["brier"],
                        report["calibrated_brier"],
                        report["stability"]["heat_mae"],
                        report["stability"]["mean_absolute_score_change"],
                    ]
                )
            lo, hi = interval(target, np.column_stack([*scores, base["scores"]]), draws)
            auc, raw, cal, heat, shift = np.mean(rows, axis=0)
            summary.append(
                dict(
                    dataset=directory.name,
                    architecture=arch,
                    n=len(idx),
                    seeds=len(scores),
                    auc=auc,
                    sd=(
                        np.std(np.array(rows)[:, 0], ddof=1)
                        if len(scores) > 1
                        else None
                    ),
                    baseline=base["metrics"]["auc"],
                    delta=auc - base["metrics"]["auc"],
                    lo=lo,
                    hi=hi,
                    raw_brier=raw,
                    cal_brier=cal,
                    heat_mae=heat,
                    score_change=shift,
                )
            )
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    (folder / "curves.json").write_text(json.dumps(curves, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    for row in summarize(p.parse_args().folder):
        print(row["dataset"], row["architecture"], round(row["auc"], 4))
