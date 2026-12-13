"""Compare exported trajectories and network probabilities against logged test runs."""
import csv
import json
import math
from pathlib import Path


def verify():
    data = json.loads(Path("flights.js").read_text(encoding="utf8").removeprefix("const flights = ")[:-1])
    for model in data:
        with (Path("results")/model["run"]/"episodes.csv").open() as fp:
            rows = [r for r in csv.DictReader(fp) if r["model"] == model["model"]
                    and int(r["seed"]) == model["seed"] and int(r["steps"]) == model["step"]]
        for i, track in enumerate(model["tracks"]):
            scenario = (3000000 if i >= 8 else 2000000) + i%8
            row = next(r for r in rows if int(r["scenario"])==scenario)
            assert len(track)-1 == int(row["length"])
            assert math.isclose(float(row["reward"]), track[-1][6], abs_tol=1e-6)
            assert (track[-1][7]=="Landed") == bool(int(row["success"]))
            for frame, nxt in zip(track, track[1:]):
                layers, value, action = frame[8:]
                assert all(math.isfinite(v) for layer in layers for v in layer)
                assert math.isfinite(value)
                probs = layers[-1]
                assert len(probs)==6 and abs(sum(probs)-1)<1e-5
                assert probs.index(max(probs))==action==nxt[5]
        print(model["model"], model["step"], "verified", len(model["tracks"]))


if __name__=="__main__":
    verify()
