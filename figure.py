"""Generate a GitHub chart from the same evidence as the regression suite."""
from evidence import run


def rows(data):
    row = data["pneumoniamnist"]["external"]
    return [(label, row[k], .5) for label, k in
            [("Raw CNN", "raw"), ("Calibrated CNN", "calibrated"), ("Fixed 50%", "constant")]]


def render(data):
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 342">',
             '<rect width="940" height="342" rx="20" fill="#0c192d"/>',
             '<g fill="#f6faff" font-family="Arial,sans-serif">',
             '<text x="38" y="60" font-size="38" font-weight="bold">Chest X-ray transfer · 190 images</text>',
             '<text x="38" y="104" font-size="27" fill="#b5c7df">External Brier score / lower is better</text>']
    values = rows(data)
    for i, (label, v, limit) in enumerate(values):
        y = 170 + i * (94 if len(values) == 2 else 64)
        color = ("#ffac7d", "#60e4c1", "#89baff")[i]
        display = f"{v} / {limit}" if isinstance(limit, int) else f"{v:.3f}"
        lines.extend([f'<text x="38" y="{y}" font-size="28">{label}</text>',
                      f'<rect x="305" y="{y-23}" width="442" height="24" fill="#253953" rx="6"/>',
                      f'<rect x="305" y="{y-23}" width="{442*v/limit:.2f}" height="24" fill="{color}" rx="6"/>',
                      f'<text x="780" y="{y}" font-size="30" fill="{color}">{display}</text>'])
    return "\n".join(lines + ["</g></svg>", ""])


if __name__ == "__main__":
    print(render(run()), end="")
