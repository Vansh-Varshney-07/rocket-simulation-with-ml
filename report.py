import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs


def report(root):
    cfg = json.loads((root/"config.json").read_text())
    with (root/"episodes.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    names = list(dict.fromkeys(r["model"] for r in rows))
    colors = dict(zip(names, ["#1664ce","#e35926","#098871","#8452ca"]))
    metrics = dict(reward="Episode return", success="Successful landings (%)",
                   fuel="Fuel consumed (%)", error="Final horizontal offset",
                   speed="Final vertical speed", length="Episode length", ms="Decision time (ms)",
                   seconds="Training time (s)", rss="Process RSS (MiB)", params="Parameters")
    if cfg["device"]=="cuda":
        metrics["vram"]="Peak GPU allocation (MiB)"
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k in metrics:
            groups[r["model"],r["split"],int(r["steps"]),k][r["seed"]].append(
                float(r[k])*(100 if k in ("fuel","success") else 1))
    stats = {}
    with (root/"summary.csv").open("w", newline="") as fp:
        out = csv.writer(fp)
        out.writerow("model split steps metric seeds mean seed_sd ci95_halfwidth".split())
        for key, group in groups.items():
            means = [np.mean(g) for g in group.values()]
            n = len(means)
            sd = np.std(means, ddof=1) if n>1 else None
            ci = t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else None
            stats[key] = np.mean(means), sd, ci
            out.writerow([*key,n,*stats[key]])
    demo = cfg["demo"]
    kind = "Control policies · No neural networks" if demo else f"PPO · {cfg.get('backend', 'pytorch')} · Architecture comparison"
    steps = sorted(set(int(r["steps"]) for r in rows))
    html = [f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Landing lab | Results</title><style>
body{{background:#f1f4f8;color:#142541;margin:4vw;font:16px/1.5 system-ui}}
header{{background:#102644;color:white;padding:32px;border-radius:16px}}
h1{{font-size:clamp(26px,4vw,52px);margin:8px 0;letter-spacing:-.04em}}
small{{color:#81e1d5;font-weight:bold;letter-spacing:.12em}}
a{{color:#1664ce;margin-right:20px}}section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:18px}}
article{{min-width:0;background:white;border-radius:14px;padding:10px;overflow:hidden}}
table{{border-collapse:collapse;width:100%;background:white}}th,td{{text-align:left;padding:12px;border-bottom:1px solid #dde4ef}}
</style><script>{get_plotlyjs()}</script>
<header><small>LANDING LAB &nbsp; / &nbsp; {kind.upper()}</small><h1>Evaluation results</h1>
{len(names)} policies &nbsp; / &nbsp; {len(cfg['seeds'])} seeds &nbsp; / &nbsp; {cfg['episodes']} scenarios per split
 &nbsp; / &nbsp; {'Partial' if cfg['partial'] else 'Full'} observations &nbsp; / &nbsp; {steps[-1]:,} training steps per seed</header>
<p><a href="episodes.csv">Episode data</a><a href="summary.csv">Summary CSV</a><a href="config.json">Run settings</a></p>
<h2>Held-out results</h2><div style="overflow:auto"><table><tr><th>Policy<th>Return<th>Success<th>Shift success<th>First 80% validation</tr>"""]
    for name in names:
        score = stats[name,"test",steps[-1],"reward"][0]
        rate, shift = [stats[name,s,steps[-1],"success"][0] for s in ("test","shift")]
        hit = next((str(i)+" steps" for i in steps if stats[name,"validation",i,"success"][0]>=80),"Unreached")
        html.append(f"<tr><td>{name}<td>{score:.2f}<td>{rate:.1f}%<td>{shift:.1f}%<td>{hit}</tr>")
    html.append("""</table></div><p>Shift starts farther from the pad. Error bars show approximate 95% t intervals across seed means when available.
    Hover for values or select a legend entry to hide a series. Use the camera icon to save a chart.</p><section>""")

    def add(fig, title, x=""):
        fig.update_layout(title=dict(text=title,font_size=17), height=350, template="plotly_white",
                          font_family="Arial", margin=dict(l=55,r=20,t=56,b=45),
                          legend=dict(orientation="h",y=-.25), xaxis_title=x)
        html.append("<article>"+fig.to_html(full_html=False, include_plotlyjs=False,
                    config=dict(responsive=True,displaylogo=False,toImageButtonOptions=dict(scale=3)))+"</article>")

    if not demo:
        for key, idx, time_axis in [("reward",0,False),("success",0,False),("reward",1,False),("reward",0,True)]:
            if idx and len(cfg["seeds"])==1:
                continue
            fig = go.Figure()
            for name in names:
                data = [stats[name,"validation",i,key] for i in steps]
                x = [stats[name,"validation",i,"seconds"][0] for i in steps] if time_axis else steps
                fig.add_scatter(x=x,y=[d[idx] for d in data],name=name,line_color=colors[name],
                                error_y=dict(array=[d[2] or 0 for d in data],visible=not idx))
            add(fig, "Validation · "+metrics[key]+(" SD" if idx else ""),
                "Mean training seconds" if time_axis else "Environment steps")
    fig = go.Figure()
    for name in names:
        fig.add_box(name=name, y=[float(r["reward"]) for r in rows if r["model"]==name and r["split"]=="test"],
                    marker_color=colors[name])
    add(fig,"Test return distribution")
    fig = go.Figure(go.Heatmap(x=["Test","Shift"],y=names,colorscale="Teal",zmin=0,zmax=100,
        texttemplate="%{z:.1f}%",z=[[stats[n,s,steps[-1],"success"][0] for s in ("test","shift")] for n in names]))
    add(fig,"Success by scenario")
    for k,title in metrics.items():
        if k == "success":
            continue
        if demo and k in ("seconds","params","vram"):
            continue
        vals = [stats[n,"test",steps[-1],k] for n in names]
        add(go.Figure(go.Bar(x=names,y=[d[0] for d in vals],marker_color=list(colors.values()),
                             error_y=dict(array=[d[2] or 0 for d in vals]))),title)
    html.append("</section><p>Costs include failed episodes. Memory is sampled in a shared process. CPU decision time includes input conversion for neural policies.</p>")
    (root/"index.html").write_text("".join(html), encoding="utf8")


if __name__=="__main__":
    import sys
    report(Path(sys.argv[1]))
