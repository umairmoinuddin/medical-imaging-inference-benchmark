"""CPU benchmark with validation-only model selection and test-time Grad-CAM."""

import copy
import hashlib
import json
import argparse
from audit import unique_indices
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
TASKS = {
    "breastmnist": ("742edef2a1fd1524b2efff4bd7ba9364", 0, [546, 78, 156]),
    "pneumoniamnist": ("8f4eceb4ccffa70c672198ea285246c6", 1, [4708, 524, 624]),
}


def load(name):
    digest, target, sizes = TASKS[name]
    path = ROOT / "data" / f"{name}.npz"
    if hashlib.md5(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Wrong dataset checksum")
    with np.load(path, allow_pickle=False) as d:
        pairs = []
        for split, n in zip(("train", "val", "test"), sizes):
            x = d[split + "_images"]
            y = d[split + "_labels"].reshape(-1)
            if x.shape != (n, 64, 64) or set(y) != {0, 1}:
                raise ValueError("Unexpected dataset layout")
            pairs.append(
                (
                    torch.from_numpy(x).unsqueeze(1).float() / 255,
                    torch.from_numpy(y == target).float(),
                )
            )
    return pairs


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(1, 12), (12, 24), (24, 48)]:
            layers.extend(
                [
                    nn.Conv2d(a, b, 3, padding=1, bias=False),
                    nn.BatchNorm2d(b),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
        self.features = nn.Sequential(
            *layers, nn.Conv2d(48, 64, 3, padding=1), nn.ReLU()
        )
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.features((x - 0.5) * 4).mean((2, 3))).flatten()


def infer(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b).sigmoid() for b in x.split(64)]).numpy()


def cam(model, x):
    model.eval()
    f = model.features((x - 0.5) * 4)
    logits = model.head(f.mean((2, 3)))
    grad = torch.autograd.grad(logits.sum(), f)[0]
    z = (grad.mean((2, 3), keepdim=True) * f).sum(1).relu().detach()
    return (z / z.amax((1, 2), keepdim=True).clamp_min(1e-9) * 255).byte().numpy()


def stats(y, p, t):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p >= t, labels=[0, 1]).ravel())
    return dict(
        auc=float(roc_auc_score(y, p)),
        threshold=float(t),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        sensitivity=tp / (tp + fn),
        specificity=tn / (tn + fp),
        accuracy=(tp + tn) / len(y),
    )


def choose(y, p):
    f, t, levels = roc_curve(y, p)
    return float(levels[1 + np.argmax((t - f)[1:])])


def fit(name, out, deduplicate=False):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    pairs = load(name)
    kept, removed = unique_indices(pairs)
    if deduplicate:
        pairs = [(a[ids], b[ids]) for (a, b), ids in zip(pairs, kept)]
    (x, y), (v, w), (test, truth) = pairs
    model = Net()
    loss = nn.BCEWithLogitsLoss(pos_weight=(1 - y).sum() / y.sum())
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = -1
    for epoch in range(12):
        model.train()
        for idx in torch.randperm(len(x)).split(64):
            opt.zero_grad()
            err = loss(model(x[idx]), y[idx])
            err.backward()
            opt.step()
        val = infer(model, v)
        score = roc_auc_score(w, val)
        print(name, epoch + 1, round(score, 4), flush=True)
        if score > best:
            best, weights, step = score, copy.deepcopy(model.state_dict()), epoch + 1
    model.load_state_dict(weights)
    torch.save(weights, out / f"{name}.pt")
    threshold = choose(w, infer(model, v))

    def pooled(a):
        return nn.functional.avg_pool2d(a, 4).flatten(1).numpy()

    baseline = LogisticRegression(C=1, max_iter=2000, class_weight="balanced").fit(
        pooled(x), y
    )
    base_t = choose(w, baseline.predict_proba(pooled(v))[:, 1])
    probs = infer(model, test)
    labels = truth.numpy().astype(int)
    base = baseline.predict_proba(pooled(test))[:, 1]
    lookup = {a.numpy().tobytes() for a in torch.cat([x, v])}
    overlap = [i for i, a in enumerate(test) if a.numpy().tobytes() in lookup]
    keep = np.ones(len(test), bool)
    keep[overlap] = False
    report = dict(
        epoch=step,
        val_auc=best,
        cnn=stats(labels, probs, threshold),
        logistic=stats(labels, base, base_t),
        exact_overlap=overlap,
        cnn_excluding_exact_matches=stats(labels[keep], probs[keep], threshold),
    )
    if deduplicate:
        report["split_sizes"] = list(map(len, kept))
        report["removed"] = removed
    print(report, flush=True)
    (out / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savetxt(
        out / f"{name}.csv",
        np.column_stack(
            [kept[2] if deduplicate else np.arange(len(test)), labels, probs, base]
        ),
        fmt=["%d", "%d", "%.9g", "%.9g"],
        delimiter=",",
        header="test_index,target,cnn_score,logistic_score",
        comments="",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unique",
        action="store_true",
        help="Keep one occurrence per exact pixel array",
    )
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error("Invalid run name")
    out = ROOT / "runs" / args.run / ("unique" if args.unique else "official")
    out.mkdir(parents=True, exist_ok=False)
    for task in TASKS:
        fit(task, out, args.unique)
