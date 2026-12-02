#!/usr/bin/env python3
"""Run the puzzle benchmark on the 4th, 8th, 12th, ... checkpoints by step."""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def training_step(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "step" not in state:
        raise SystemExit(f"Missing training step in {path}")
    return int(state["step"])


def run_benchmark(benchmark, checkpoint):
    # Keep stderr live for tqdm and engine errors. Only stdout contains SCORE.
    result = subprocess.run(
        [sys.executable, benchmark, checkpoint],
        cwd=benchmark.parent, stdout=subprocess.PIPE, text=True, check=True,
    )
    match = re.search(r"^SCORE: (\d+)/(\d+)$", result.stdout, re.MULTILINE)
    if match is None:
        raise SystemExit(f"No SCORE line from {benchmark.name} for {checkpoint}")
    return tuple(map(int, match.groups()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("versions", nargs="?", type=Path,
                        default=Path("/mnt/photos/checkpoints/run-3m/versions"))
    parser.add_argument("--output", type=Path, default=Path("puzzles_by_step.png"))
    args = parser.parse_args()

    benchmark = Path(__file__).resolve().with_name("benchmark.py")
    if not benchmark.is_file():
        parser.error(f"Place this script beside benchmark.py (expected {benchmark})")
    if not args.versions.is_dir():
        parser.error(f"Checkpoint directory does not exist: {args.versions}")

    versions = args.versions.resolve()
    checkpoints = sorted(
        (training_step(path), path) for path in versions.iterdir()
        if re.fullmatch(r"[0-9a-fA-F]{64}", path.name) and path.is_file()
    )
    selected = checkpoints[3::4]
    if not selected:
        parser.error(f"Need at least four checkpoints in {versions}, found {len(checkpoints)}")

    steps, scores = [], []
    for i, (step, path) in enumerate(selected, start=1):
        print(f"[{i}/{len(selected)}] Step {step}, checkpoint {path.name}", flush=True)
        solved, total = run_benchmark(benchmark, path)
        print(f"Step {step}: {solved}/{total} puzzles solved", flush=True)
        steps.append(step)
        scores.append(solved)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(steps, scores, marker="o")
    ax.set(xlabel="Training step", ylabel="Puzzles solved correctly")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.25)
    fig.savefig(args.output, dpi=160)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
