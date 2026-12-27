"""Keep the first occurrence in train, validation, test order, regardless of label."""

import numpy as np


def unique_indices(pairs):
    seen = {}
    kept, removed = [], []
    for split, (images, labels) in zip(("train", "val", "test"), pairs, strict=True):
        indices = []
        for i, (x, y) in enumerate(zip(images, labels, strict=True)):
            identity = np.asarray(x).tobytes()
            if identity in seen:
                first, index, label = seen[identity]
                removed.append(
                    dict(
                        split=split,
                        index=i,
                        first_split=first,
                        first_index=index,
                        conflicting_label=bool(label != int(y)),
                    )
                )
            else:
                seen[identity] = (split, i, int(y))
                indices.append(i)
        kept.append(indices)
    return kept, removed
