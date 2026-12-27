"""Export PyTorch weights as JSON, fold batch norm and verify against PyTorch."""

from train import Net, ROOT, TASKS, cam, infer, load
import json
import numpy as np
import torch
from torch import nn
import base64


def pack(name):
    net = Net().eval()
    results = ROOT / "results"
    net.load_state_dict(
        torch.load(results / f"{name}.pt", map_location="cpu", weights_only=True)
    )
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
    test, y = load(name)[2]
    report = json.loads((results / f"{name}.json").read_text())
    reference = np.loadtxt(results / f"{name}.csv", delimiter=",", skiprows=1)
    p = infer(net, test)
    np.testing.assert_allclose(reference[:, 2], p, atol=1e-6)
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
                label=int(y[i]),
                image=enc(a),
                expected=float(p[i]),
                baseline=float(reference[i, 3]),
                heat=enc(maps[i]),
            )
            for i, a in enumerate((test * 255).byte().numpy())
        ],
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    tasks = {n: pack(n) for n in TASKS}
    page = (
        (ROOT / "template.html")
        .read_text()
        .replace("/*ENGINE*/", (ROOT / "engine.js").read_text())
        .replace("/*PACK*/", json.dumps(tasks, separators=(",", ":")))
    )
    (ROOT / "Inference.html").write_text(page)
