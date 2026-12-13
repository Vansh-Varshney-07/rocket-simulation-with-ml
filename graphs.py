"""Create portable SVG figures from the recorded benchmark episodes."""
import csv
from pathlib import Path
from statistics import mean

OUT = Path("graphs")
OUT.mkdir(exist_ok=True)
with Path("results/flight-comparison/episodes.csv").open() as source:
    rows = list(csv.DictReader(source))
names = list(dict.fromkeys(r["model"] for r in rows))
colors = ["#2363ce", "#a14cba", "#008978", "#cd5627"]
charts = [
    ("success", "Standard landing success", "success", "%", "test"),
    ("return", "Standard episode return", "reward", "points", "test"),
    ("shift", "Shifted episode return", "reward", "points", "shift"),
    ("offset", "Final horizontal error", "error", "sim units", "test"),
    ("speed", "Final vertical speed", "speed", "sim units / s", "test"),
    ("fuel", "Fuel consumed", "fuel", "%", "test"),
    ("duration", "Episode length", "length", "steps", "test"),
    ("latency", "Decision latency", "ms", "ms", "test"),
    ("size", "Trainable parameters", "params", "parameters", "test"),
    ("training", "Training time", "seconds", "seconds", "test"),
]


def label(x, y, text, size=17, fill="#172844", anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{text}</text>'


for number, (slug, title, key, unit, split) in enumerate(charts, 1):
    values = [mean(float(r[key]) for r in rows if r["model"]==name and r["split"]==split)
              * (100 if unit=="%" else 1) for name in names]
    low = min(0, *values)
    high = 100 if unit=="%" else max(0, *values)
    scale = 345 / (high-low or 1)
    zero = 165 - low*scale
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 310" width="660" height="310" font-family="Arial,sans-serif">',
           f'<title>{title}</title><rect width="660" height="310" rx="14" fill="#f2f6fb"/>',
           label(24,37,title,24), label(631,36,f"{number:02d}",18,"#526582","end"),
           label(24,65,unit+"   /   "+("8 "+split+" episodes" if key not in ("params","seconds") else "one run per model"),15,"#526582"),
           f'<path d="M{zero} 84v197" stroke="#657993" stroke-width="2"/>']
    for i,(name,value,color) in enumerate(zip(names,values,colors)):
        y = 94 + i*49
        width = abs(value)*scale
        x = zero-width if value<0 else zero
        display = f"{value:,.0f}" if key=="params" else f"{value:.2f}"
        svg += [label(24,y+19,name),f'<rect x="{x}" y="{y}" width="{width}" height="26" rx="4" fill="{color}"/>',
                label(631,y+19,display,18,color,"end")]
    (OUT/f"{slug}.svg").write_text("".join(svg)+"</svg>",encoding="utf8")
