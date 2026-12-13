"""Run independent matched experiments after connecting the models."""
import subprocess
import sys
from pathlib import Path

CASES = {
    "primary": [],
    "masked": ["--partial"],
    "no_history": ["--partial", "--history", "1"],
    "small": ["--width", "32"],
    "large": ["--width", "128"],
    "low_lr": ["--lr", "0.0001"],
    "high_lr": ["--lr", "0.001"],
}

if __name__ == "__main__":
    for name in sys.argv[1:] or CASES:
        path = Path("results") / name
        if (path/"index.html").exists():
            print("Already complete", name)
            continue
        subprocess.run([sys.executable, "bench.py", "--out", str(path), *CASES[name]], check=True)
