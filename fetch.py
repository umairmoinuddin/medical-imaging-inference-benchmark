"""Download only the two versioned MedMNIST files. Verify before use."""

import hashlib
import urllib.request
from train import TASKS, ROOT

if __name__ == "__main__":
    (ROOT / "data").mkdir(exist_ok=True)
    for name, (digest, _, _) in TASKS.items():
        target = ROOT / "data" / f"{name}.npz"
        if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == digest:
            continue
        url = f"https://zenodo.org/records/10519652/files/{name}_64.npz?download=1"
        data = urllib.request.urlopen(url, timeout=120).read()
        if hashlib.md5(data).hexdigest() != digest:
            raise ValueError(name)
        target.write_bytes(data)
