"""Draw the paired accuracy gaps on the two transfer benchmarks."""

import csv
import math
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, indent, tostring

RES = Path(__file__).parent / "results"
NAMES = {
    "jev-1.14": "Jev 1.14",
    "jev-1.16": "Jev 1.16",
    "gpt-6-luna-decision": "GPT-6 Luna Decision",
    "gemini-decision-1": "Gemini Decision 1",
    "gemini-decision-2": "Gemini Decision 2",
}


def draw():
    with (RES / "paired.csv").open() as stream:
        gaps = {
            (r["split"], r["comparator"]): [
                100 * float(r[k]) for k in ("low95", "delta", "high95")
            ]
            for r in csv.DictReader(stream)
            if r["model"] == "modern-final"
            and r["metric"] == "accuracy"
            and r["split"] in ("confirm", "external")
        }
    bound = 5 * math.ceil(max(abs(v) for vals in gaps.values() for v in vals) / 5)
    svg = Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": "0 0 1000 359",
            "width": "1000",
            "height": "359",
            "font-family": "Arial,sans-serif",
        },
    )
    SubElement(
        svg, "title"
    ).text = "ModernBERT minus Go model accuracy with paired task bootstrap intervals"
    SubElement(svg, "rect", width="1000", height="359", rx="12", fill="#f5f8fb")

    def text(x, y, s, size=17, anchor="start", color="#19324c", weight="400"):
        SubElement(
            svg,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            **{"text-anchor": anchor, "font-size": str(size), "font-weight": weight},
        ).text = s

    text(24, 34, "Accuracy gap in percentage points", 23, weight="700")
    text(975, 34, "ModernBERT minus each Go model", 18, "end")
    text(24, 78, "Go model", 19, weight="700")
    for i, name in enumerate(NAMES.values()):
        text(24, 117 + 39 * i, name, 18)
    for x, (split, title) in zip(
        [390, 770],
        [
            ("confirm", "Unseen teams · 160 tasks"),
            ("external", "Cross-sector · 96 tasks"),
        ],
    ):
        text(x + 25, 78, title, 19, "middle", weight="700")
        for dx in (-140, 0, 140):
            color = "#8799af" if dx == 0 else "#d3deea"
            SubElement(svg, "path", d=f"M{x + dx} 91v198", stroke=color)
            text(x + dx, 309, f"{dx * bound // 140:+d}" if dx else "0", 16, "middle")
        for i, model in enumerate(NAMES):
            lo, delta, hi = gaps[split, model]
            a, b, c = [round(x + v * 140 / bound, 2) for v in (lo, delta, hi)]
            y = 111 + 39 * i
            color = "#006c61" if lo > 0 else "#a43b22" if hi < 0 else "#50647b"
            SubElement(
                svg,
                "path",
                d=f"M{a} {y}H{c} M{a} {y - 5}v10 M{c} {y - 5}v10",
                stroke=color,
                **{"stroke-width": "2.5"},
            )
            SubElement(svg, "circle", cx=str(b), cy=str(y), r="5.5", fill=color)
            text(x + 206, y + 6, f"{delta:+.1f}", 18, "end", color, "700")
    text(
        24,
        341,
        "Positive values favor ModernBERT. Lines show 95% intervals from 10,000 paired task resamples.",
        18,
    )
    indent(svg)
    (RES / "accuracy-gaps.svg").write_text(tostring(svg, encoding="unicode") + "\n")


if __name__ == "__main__":
    draw()
