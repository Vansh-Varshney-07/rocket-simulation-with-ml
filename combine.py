"""Collect the four separately timed runs into one comparison report."""
import csv
import json
from pathlib import Path
from models import ARCHITECTURES, BACKENDS
from report import report


def combine():
    rows = []
    reference = None
    dest = Path("results/flight-comparison")
    for name in ARCHITECTURES:
        root = Path("results/flight-" + name)
        cfg = json.loads((root/"config.json").read_text())
        assert cfg["backend"] == BACKENDS[name]
        shared = {k:v for k,v in cfg.items() if k not in ("out","backend","models")}
        if reference is not None and shared != reference:
            raise ValueError("Incompatible experiments")
        reference = shared
        with (root/"episodes.csv").open() as fp:
            reader = csv.DictReader(fp)
            run = list(reader)
        for split in ("test","shift"):
            held = [r for r in run if r["split"]==split]
            assert len(held) == cfg["episodes"] * len(cfg["seeds"])
            print(name, split, sum(int(r["success"]) for r in held), "/", len(held),
                  "return", round(sum(float(r["reward"]) for r in held)/len(held), 3))
        rows.extend(run)
    dest.mkdir(exist_ok=True)
    (dest/"config.json").write_text(json.dumps(dict(reference, models=ARCHITECTURES,
        backend="mixed", frameworks=BACKENDS, out=str(dest)), indent=2))
    with (dest/"episodes.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report(dest)


if __name__ == "__main__":
    combine()
