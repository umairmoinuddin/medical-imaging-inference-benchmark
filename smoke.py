"""One CPU epoch and in-memory JavaScript parity without medical data."""

import subprocess
import torch
import numpy as np
from experiment import fit_net
from export import encode, render
from train import infer, choose

torch.set_num_threads(2)
torch.manual_seed(7)
pairs = [
    (torch.randint(256, (n, 1, 64, 64)).float() / 255, torch.arange(n).float() % 2)
    for n in (16, 8, 6)
]
net, _, _ = fit_net(pairs, "cnn", 42, 1)
x, y = pairs[2]
cut = choose(pairs[1][1], infer(net, pairs[1][0]))
ref = np.column_stack([np.arange(len(y)), y.numpy(), infer(net, x), np.zeros(len(y))])
page = render({"synthetic": encode(net, x, y, ref, {"cnn": {"threshold": float(cut)}})})
subprocess.run(
    [
        "node",
        "-e",
        "require('./check.js')(require('fs').readFileSync(0,'utf8'),{synthetic:6})",
    ],
    input=page,
    text=True,
    check=True,
)
