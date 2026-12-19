import json
from pathlib import Path


def blocks(split):
    sectors = json.loads(Path(__file__).with_name("contrasts.json").read_text())
    selection = {"train": slice(0, 50), "dev": slice(50, 60), "test": slice(60, None)}
    for name in list(sectors)[selection[split]]:
        for j, (a, b, c, x, y) in enumerate(sectors[name]):
            yield name, f"{name}-{j}", [(a, [c, y], [c, x]), (b, [c, x], [c, y])]
