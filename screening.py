"""Label-blind train-first grouping, with original indices retained for auditing."""

import numpy as np


def screen(pairs, cut=0.99, patient_ids=None):
    names = ("train", "val", "test")
    sizes = [len(x) for x, y in pairs]
    if len(sizes) != 3 or any(len(y) != len(x) for x, y in pairs):
        raise ValueError("Expected three aligned splits")
    if patient_ids is not None:
        if list(map(len, patient_ids)) != sizes:
            raise ValueError("Patient IDs must align with splits")
        if any(
            v is None or not str(v).strip() or str(v).lower() in ("none", "nan", "null")
            for ids in patient_ids
            for v in ids
        ):
            raise ValueError("Missing patient ID")
    matrix = np.concatenate(
        [np.asarray(x).reshape(len(x), -1) for x, y in pairs]
    ).astype("float64")
    matrix -= matrix.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Constant image")
    matrix /= norms
    labels = np.concatenate([np.asarray(y).reshape(-1) for x, y in pairs])
    ids = [(s, i) for s, n in enumerate(sizes) for i in range(n)]
    kept = [[], [], []]
    drops = []
    owners = {}
    # Compare with ALL earlier images including discarded rows to block chains.
    for start in range(0, len(matrix), 256):
        cross = matrix[start : start + 256] @ matrix[: start + 256].T
        for k, row in enumerate(cross):
            j = start + k
            s, i = ids[j]
            prev = int(row[:j].argmax()) if j else None
            reason = "similar" if j and row[prev] > cut else None
            if patient_ids is not None:
                owner = owners.setdefault(str(patient_ids[s][i]), j)
                if ids[owner][0] != s:
                    prev = owner
                    reason = "patient"
            if reason:
                a, b = ids[prev]
                drops.append(
                    dict(
                        split=names[s],
                        index=i,
                        prior_split=names[a],
                        prior_index=b,
                        reason=reason,
                        r=float(row[prev]),
                        conflicting_label=bool(labels[j] != labels[prev]),
                    )
                )
            else:
                kept[s].append(i)
    return kept, drops
