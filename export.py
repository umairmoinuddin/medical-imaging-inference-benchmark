"""Export PyTorch weights as JSON, fold batch norm and verify against PyTorch."""

from train import Net, ROOT, TASKS, cam, infer, load
import json
import numpy as np
import torch
from torch import nn
import base64


import argparse


def pack(name, results, screened=False):
    stem = results / name / "cnn-42" if screened else results / name
    net = Net().eval()
    net.load_state_dict(
        torch.load(stem.with_suffix(".pt"), map_location="cpu", weights_only=True)
    )
    test, y = load(name)[2]
    report = json.loads(stem.with_suffix(".json").read_text())
    reference = np.loadtxt(stem.with_suffix(".csv"), delimiter=",", skiprows=1)
    ids = reference[:, 0].astype(int)
    if screened:
        baseline = json.loads((results / name / "baseline.json").read_text())
        np.testing.assert_array_equal(
            ids, json.loads((results / name / "audit.json").read_text())["kept"][2]
        )
        reference[:, 3] = baseline["scores"]
        report.update(logistic=baseline["metrics"], exact_overlap=[])
    return encode(net, test[ids], y[ids], reference, report)


def encode(net, test, y, reference, report):
    layers = []
    for i in (0, 4, 8, 12):
        layer = net.features[i]
        if i < 12:
            layer = nn.utils.fuse_conv_bn_eval(layer, net.features[i + 1])
        layers.append(
            dict(
                weights=layer.weight.flatten().tolist(),
                bias=layer.bias.tolist(),
                pool=i < 12,
            )
        )
    p = infer(net, test)
    np.testing.assert_allclose(reference[:, 2], p, atol=1e-5)
    np.testing.assert_array_equal(reference[:, 1], y.numpy())
    maps = np.concatenate([cam(net, b) for b in test.split(64)])

    def enc(a):
        return base64.b64encode(a.tobytes()).decode()

    return dict(
        layers=layers,
        head=net.head.weight.flatten().tolist(),
        bias=net.head.bias.item(),
        metrics=report,
        samples=[
            dict(
                index=int(reference[i, 0]),
                label=int(y[i]),
                image=enc(a),
                expected=float(p[i]),
                baseline=float(reference[i, 3]),
                heat=enc(maps[i]),
            )
            for i, a in enumerate((test * 255).byte().numpy())
        ],
    )


def render(tasks):
    return (
        (ROOT / "template.html")
        .read_text()
        .replace("/*ENGINE*/", (ROOT / "engine.js").read_text())
        .replace("/*PACK*/", json.dumps(tasks, separators=(",", ":"), allow_nan=False))
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run")
    parser.add_argument("--screened")
    args = parser.parse_args()
    results = ROOT / "runs" / args.run if args.run else ROOT / "results"
    tasks = {n: pack(n, results / "official" if args.run else results) for n in TASKS}
    tasks.update({"unique/" + n: pack(n, results / "unique") for n in TASKS})
    if args.screened:
        tasks.update(
            {
                "screened/" + n: pack(n, ROOT / "runs" / args.screened, True)
                for n in TASKS
            }
        )
    (ROOT / "Inference.html").write_text(render(tasks))
