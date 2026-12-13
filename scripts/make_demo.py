"""Generate synthetic hourly buoy data. No network or credentials are used."""
import argparse
import csv
from datetime import datetime, timedelta
from math import pi, sin
from pathlib import Path
from random import Random

DEFAULT = Path(__file__).resolve().parents[1] / "dataset" / "buoy" / "SyntheticDemo.csv"


def write_demo(path, hours=504):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = Random(2026)
    start = datetime(2025, 1, 1)
    with path.open("x", encoding="utf-8", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["time", "Wave_Height_Significant", "Wind_Speed"])
        for i in range(hours):
            wave = 1.6 + 0.50 * sin(2 * pi * i / 24) + 0.35 * sin(2 * pi * i / 91) + rng.uniform(-0.12, 0.12)
            wind = 6 + 1.5 * sin(2 * pi * (i - 3) / 24) + rng.uniform(-0.5, 0.5)
            out.writerow([(start + timedelta(hours=i)).isoformat(sep=" "), f"{wave:.3f}", f"{wind:.3f}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    try:
        write_demo(args.output)
    except FileExistsError:
        parser.exit(2, f"Will not overwrite existing file: {args.output}\n")
    print(f"Wrote synthetic demo data: {args.output}")


if __name__ == "__main__":
    main()
