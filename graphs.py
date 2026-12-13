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

from statistics import median, quantiles
from math import ceil

ink = "#162c47"
muted = "#506580"
grid = "#cbd8e7"
steps = sorted({int(r["steps"]) for r in rows})
svg = []


def data(name, key, split="test", step=None):
    return [float(r[key]) for r in rows if r["model"] == name and r["split"] == split
            and (step is None or int(r["steps"]) == step)]


def text(x, y, value, size=16, color=ink, anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{value}</text>')


def line(x, y, x2, y2, color=grid, width=1):
    svg.append(f'<path d="M{x} {y}L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')


def dot(x, y, color, radius=6, fill=None):
    svg.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{fill or color}" stroke="{color}" stroke-width="2"/>')


def rect(x, y, w, h, color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{color}"/>')


def start(title, subtitle):
    svg[:] = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 360" width="660" height="360" font-family="Arial,sans-serif">',
              f'<title>{title}</title>']
    rect(0, 0, 660, 360, "#f3f7fc")
    text(24, 37, title, 25)
    text(24, 65, subtitle, 16, muted)


def save(slug):
    (OUT/f"{slug}.svg").write_text("".join(svg)+"</svg>", encoding="utf8")


def labelled_rows():
    for i, (name, color) in enumerate(zip(names, colors)):
        y = 113 + 55*i
        text(22, y+6, name, 17)
        yield name, color, y


def legend():
    for i, name in enumerate(names):
        dot(61+i*140, 335, colors[i], 5)
        text(75+i*140, 341, name)


def axis(lo, hi):
    def pos(v):
        return 158 + (v-lo)*455/(hi-lo)
    for i in range(5):
        v = lo+(hi-lo)*i/4
        line(pos(v), 88, pos(v), 301)
        text(pos(v), 331, f"{v:g}", 15, muted, "middle")
    return pos


start("Episode return distribution", "Share of standard episodes at or below each return")
for pct in (0, 25, 50, 75, 100):
    y = 273 - pct*1.8
    line(79,y,615,y)
    text(68,y+5,f"{pct}%",15,muted,"end")
for v in range(-30,31,15):
    text(347+v*8.9,302,v,15,muted,"middle")
for name,color in zip(names,colors):
    values = sorted(data(name, "reward"))
    path = "M79 273"
    for j,v in enumerate(values,1):
        path += f" H{347+v*8.9} V{273-180*j/len(values)}"
    svg.append(f'<path d="{path} H615" fill="none" stroke="{color}" stroke-width="3"/>')
legend()
save("cumulative")

start("Learning curves", "Mean validation return at five checkpoints   /   Training steps")
for v in range(-30, 31, 15):
    y = 186 - v*3
    line(63, y, 610, y, muted if v==0 else grid)
    text(50, y+5, v, 15, muted, "end")
for step in steps:
    text(63+547*step/steps[-1], 304, f"{step:,}", 15, muted, "middle")
for name, color in zip(names, colors):
    pts = [(63+547*s/steps[-1], 186-3*mean(data(name,"reward","validation",s))) for s in steps]
    for p, q in zip(pts, pts[1:]):
        line(*p, *q, color, 3)
    for p in pts:
        dot(*p, color, 4, "white")
legend()
save("learning")

start("Validation success", "Landings out of eight starts   /   Darker cells mean more landings")
for j, step in enumerate(steps):
    text(198+j*95, 337, f"{step:,}", 15, muted, "middle")
for name, _, y in labelled_rows():
    for j, step in enumerate(steps):
        n = int(sum(data(name, "success", "validation", step)))
        rect(153+j*95, y-21, 90, 44, f"rgb({230-26*n},{239-18*n},{250-10*n})")
        text(198+j*95, y+6, n, 18, "white" if n>=5 else ink, "middle")
save("heatmap")

start("Return under shifted starts", "Mean return   /   Filled = standard   /   Open = shifted")
x = axis(-25, 5)
for name, color, y in labelled_rows():
    a,b = [x(mean(data(name,"reward",s))) for s in ("test","shift")]
    line(a,y,b,y,color,3)
    dot(a,y,color,7)
    dot(b,y,color,7,"white")
save("shift")

for slug, title, key, lo, hi in [
    ("return","Standard episode returns","reward",-30,30),
    ("speed","Final vertical speed","speed",0,2),
    ("latency","Decision latency in ms","ms",0,ceil(max(float(r["ms"]) for r in rows if r["split"]=="test")))]:
    start(title, "Eight standard starts   /   Range, middle 50% and median")
    x = axis(lo, hi)
    for name, color, y in labelled_rows():
        values = data(name,key)
        a,m,b = quantiles(values, method="inclusive")
        line(x(min(values)),y,x(max(values)),y,color,3)
        for v in (min(values),max(values)):
            line(x(v),y-8,x(v),y+8,color,2)
        rect(x(a),y-14,x(b)-x(a),28,color)
        line(x(m),y-15,x(m),y+15,ink,3)
    save(slug)

for slug, title, key, limit in [
        ("offset","Final horizontal error","error",2.2),
        ("duration","Episode length in steps","length",160)]:
    start(title, "Each dot is one standard test episode   /   Black tick = median")
    x = axis(0, limit)
    for name, color, y in labelled_rows():
        values = data(name,key)
        for j,v in enumerate(values):
            dot(x(v),y+(j-3.5)*5,color,4,"white")
        line(x(median(values)),y-21,x(median(values)),y+21,ink,3)
    save(slug)

start("Fuel use and return", "Standard episodes   /   Horizontal = fuel used   /   Vertical = return")
for v in range(-30,31,15):
    line(64,185-v*3,610,185-v*3)
    text(50,190-v*3,v,15,muted,"end")
for i in range(5):
    text(64+136.5*i,302,f"{25*i}%",15,muted,"middle")
for name,color in zip(names,colors):
    for fuel,reward in zip(data(name,"fuel"),data(name,"reward")):
        dot(64+546*fuel,185-3*reward,color,5,"white")
legend()
save("fuel")

for slug,title,key in [("size","Trainable parameters","params"),("training","Training time in seconds","seconds")]:
    start(title,"One CPU run per model   /   49,152 steps")
    vals = [mean(data(n,key)) for n in names]
    for (name,color,y),v in zip(labelled_rows(),vals):
        w = 355*v/max(vals)
        if key=="params":
            rect(151,y-13,w,26,color)
        else:
            line(151,y,151+w,y,color,4)
            dot(151+w,y,color,8)
        text(628,y+6,f"{v:,.0f}" if key=="params" else f"{v:.1f}",18,ink,"end")
    save(slug)
