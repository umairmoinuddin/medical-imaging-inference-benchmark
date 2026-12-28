"""Locked, out-of-source evaluation. Never persist external images or identifiers."""

import argparse
import csv
import io
import json
import hashlib
import zipfile
import numpy as np
import torch
from PIL import Image, ImageOps
from experiment import sha, save
from train import ROOT, Net, infer, stats
from analysis import bins

ARCHIVES = {
    "breastmnist": ("BUSBRA.zip", "1f8b2be6476d58fc97bfb5e5a1ea9bab"),
    "pneumoniamnist": ("nigeria.zip", "a04ce100eb5ef6df4cc0352efa25028c"),
}


def archive(task):
    fname, digest = ARCHIVES[task]
    path = ROOT / "data" / fname
    if hashlib.md5(path.read_bytes()).hexdigest() != digest:
        raise ValueError(fname)
    return zipfile.ZipFile(path)


def preprocess(data, chest=False):
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        if chest:
            edge = min(im.size)
            left, top = (im.width - edge) // 2, (im.height - edge) // 2
            im = im.crop((left, top, left + edge, top + edge))
        return np.asarray(im.resize((64, 64), Image.Resampling.BILINEAR))


def brazil(z):
    for row in csv.DictReader(z.read("BUSBRA/bus_data.csv").decode().splitlines()):
        label = {"malignant": 1, "benign": 0}[row["Pathology"]]
        yield row["Case"], label, preprocess(
            z.read("BUSBRA/Images/" + row["ID"] + ".png")
        )


def evaluate(folder, task, reader):
    folder = folder / task
    file = folder / "cnn-42.pt"
    rep = json.loads(file.with_suffix(".json").read_text())
    if sha(file) != rep["weights_sha256"]:
        raise ValueError("Unexpected checkpoint")
    net = Net()
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    with archive(task) as z:
        keys, labels, pixels = zip(*reader(z))
    if len(keys) != {"breastmnist": 1875, "pneumoniamnist": 190}[task]:
        raise ValueError("Incomplete archive")
    p = infer(net, torch.from_numpy(np.stack(pixels)).float().unsqueeze(1) / 255)
    groups = {}
    for key, y, v in zip(keys, labels, p):
        truth, values = groups.setdefault(key, (y, []))
        if truth != y:
            raise ValueError("Conflicting labels within case")
        values.append(float(v))
    y = np.array([r[0] for r in groups.values()])
    scores = np.array([np.mean(r[1]) for r in groups.values()])
    scale = rep["calibration"]
    clip = np.clip(scores, 1e-6, 1 - 1e-6)
    q = 1 / (
        1 + np.exp(-(np.log(clip / (1 - clip)) * scale["slope"] + scale["intercept"]))
    )
    report = dict(
        images=len(p),
        units=len(y),
        positives=int(y.sum()),
        weights=sha(file),
        metrics=stats(y, scores, rep["cnn"]["threshold"]),
        brier=float(np.mean((y - scores) ** 2)),
        calibrated_brier=float(np.mean((y - q) ** 2)),
        raw_bins=bins(y, scores),
        cal_bins=bins(y, q),
    )
    save(folder / "external.json", report)
    print(task, len(y), report["metrics"])


def nigeria(z):
    for path in sorted(z.namelist()):
        if path.lower().endswith((".png", ".jpg")):
            yield path, {"NORMAL": 0, "PNEUMONIA": 1}[path.split("/")[1]], preprocess(
                z.read(path), True
            )


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    args = parser.parse_args()
    evaluate(ROOT / "runs" / args.run, "breastmnist", brazil)
    evaluate(ROOT / "runs" / args.run, "pneumoniamnist", nigeria)
