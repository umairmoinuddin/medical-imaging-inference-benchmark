"""Run from the repository root with a new run name. No writes to reference results."""

import argparse
import copy
import hashlib
import json
import platform
import numpy as np
import torch
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn
from train import ROOT, TASKS, load, infer, choose, stats, cam
from networks import network
from screening import screen


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def fit_net(pairs, arch, seed, epochs):
    torch.manual_seed(seed)
    (x, y), (v, w), _ = pairs
    net = network(arch).to(memory_format=torch.channels_last)
    loss = nn.BCEWithLogitsLoss(pos_weight=(1 - y).sum() / y.sum())
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    best = -1
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(x)).split(64):
            opt.zero_grad()
            err = loss(
                net(x[idx].contiguous(memory_format=torch.channels_last)), y[idx]
            )
            err.backward()
            opt.step()
        score = roc_auc_score(w, infer(net, v))
        if score > best:
            best, weights, step = score, copy.deepcopy(net.state_dict()), epoch + 1
    net.load_state_dict(weights)
    return net.eval(), step, float(best)


def calibrate(w, val, test):
    def logit(p):
        x = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
        return np.log(x / (1 - x))[:, None]

    lr = LogisticRegression(C=1).fit(logit(val), w)
    return lr.predict_proba(logit(test))[:, 1], dict(
        slope=lr.coef_.item(), intercept=lr.intercept_.item()
    )


def stability(net, test, p):
    def heat(x):
        return np.concatenate([cam(net, b) for b in x.split(64)]).astype(float) / 255

    a = heat(test)
    shifted = (test + 0.03).clamp(0, 1)
    b = heat(shifted)
    mask = (a.max((1, 2)) > 0) & (b.max((1, 2)) > 0)
    return dict(
        shift=0.03,
        mean_absolute_score_change=float(np.abs(p - infer(net, shifted)).mean()),
        heat_mae=float(np.abs(a - b).mean()),
        both_active=int(mask.sum()),
        peak_agreement=(
            float(
                (
                    a[mask].reshape(-1, 64).argmax(1)
                    == b[mask].reshape(-1, 64).argmax(1)
                ).mean()
            )
            if mask.any()
            else None
        ),
    )


def baseline(pairs):
    (x, y), (v, w), (test, _) = pairs

    def pool(t):
        return nn.functional.avg_pool2d(t, 4).flatten(1).numpy()

    lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(pool(x), y)
    return [lr.predict_proba(pool(a))[:, 1] for a in (v, test)]


def run_one(pairs, ids, arch, seed, epochs, out):
    (x, y), (v, w), (test, truth) = pairs
    net, step, auc = fit_net(pairs, arch, seed, epochs)
    file = out / f"{arch}-{seed}"
    torch.save(net.state_dict(), file.with_suffix(".pt"))
    net = net.to(memory_format=torch.contiguous_format)
    val = infer(net, v)
    p = infer(net, test)
    t = choose(w, val)
    calibrated, scaler = calibrate(w, val, p)
    target = truth.numpy().astype(int)
    report = dict(
        arch=arch,
        seed=seed,
        epoch=step,
        val_auc=auc,
        cnn=stats(target, p, t),
        brier=float(np.mean((target - p) ** 2)),
        calibrated_brier=float(np.mean((target - calibrated) ** 2)),
        calibration=scaler,
        parameters=sum(a.numel() for a in net.parameters()),
        stability=stability(net, test, p),
        weights_sha256=sha(file.with_suffix(".pt")),
    )
    np.savetxt(
        file.with_suffix(".csv"),
        np.column_stack([ids, target, p, calibrated]),
        delimiter=",",
        fmt=["%d", "%d", "%.12g", "%.12g"],
        header="test_index,target,raw,calibrated",
        comments="",
    )
    save(file.with_suffix(".json"), report)
    print(out.name, arch, seed, round(report["cnn"]["auc"], 4), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73, 101])
    parser.add_argument(
        "--architectures", nargs="+", default=["cnn", "residual", "dense", "mbconv"]
    )
    args = parser.parse_args()
    if not args.name.isidentifier():
        raise ValueError("Choose a simple run ID")
    folder = ROOT / "runs" / args.name
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    save(
        folder / "run.json",
        dict(
            config=vars(args),
            torch=torch.__version__,
            numpy=np.__version__,
            sklearn=sklearn.__version__,
            python=platform.python_version(),
            cutoff=0.99,
            files={
                f.name: sha(f)
                for f in [*ROOT.glob("*.py"), *(ROOT / "data").glob("*mnist.npz")]
            },
        ),
    )
    for name in TASKS:
        pairs = load(name)
        kept, removed = screen(pairs)
        pairs = [(x[idx], y[idx]) for (x, y), idx in zip(pairs, kept)]
        out = folder / name
        out.mkdir()
        save(out / "audit.json", dict(kept=kept, removed=removed))
        v, b = baseline(pairs)
        save(
            out / "baseline.json",
            dict(
                scores=b.tolist(),
                metrics=stats(pairs[2][1].numpy(), b, choose(pairs[1][1], v)),
            ),
        )
        for arch in args.architectures:
            for seed in args.seeds:
                run_one(pairs, kept[2], arch, seed, args.epochs, out)


if __name__ == "__main__":
    main()
