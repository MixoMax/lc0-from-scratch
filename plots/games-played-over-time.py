import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
import os

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter

def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint_dir", type=Path)

    args = p.parse_args()

    values = []
    for checkpoint in tqdm(list(os.listdir(args.checkpoint_dir))):
        fp = args.checkpoint_dir / checkpoint
        state = torch.load(fp, weights_only=True, map_location="cpu")
        games = state.get("games")
        _time = os.path.getmtime(fp)
        if games is not None and _time is not None:
            values.append((games, _time))

    _start_time = min(v[1] for v in values)
    normalized_values = [(games, (_time - _start_time) / 3600) for games, _time in values]  # Convert to hours

    normalized_values.sort(key=lambda x: x[0])

    games, times = zip(*normalized_values)



    # Sort chronologically so each rate uses consecutive checkpoints.
    times, games = np.asarray(times, dtype=float), np.asarray(games, dtype=float)
    order = np.argsort(times, kind="stable")
    points = np.column_stack((times[order], games[order]))

    segments = np.stack((points[:-1], points[1:]), axis=1)
    hours_elapsed, games_played = np.diff(points, axis=0).T

    # A pair with identical timestamps has no defined games-per-hour rate.
    valid = hours_elapsed > 0
    if not valid.any():
        raise ValueError("The plot needs at least two distinct checkpoint times.")

    rates = games_played[valid] / hours_elapsed[valid]
    spread = np.ptp(rates)
    if spread == 0:
        percentages = np.full_like(rates, 50.0)  # All segments have the same rate.
    else:
        percentages = 100 * (rates - rates.min()) / spread

    ax = plt.gca()
    line = LineCollection(
        segments[valid], cmap="viridis", norm=Normalize(0, 100), linewidths=2
    )
    line.set_array(percentages)
    ax.add_collection(line)
    ax.autoscale_view()

    ax.figure.colorbar(
        line, ax=ax, label="Relative games per hour", format=PercentFormatter(100)
    )
    
    try:
        plt.savefig("/mnt/photos/checkpoints/run-3m/plots/games_played_over_time.png", dpi=600)
    except Exception as e:
        print(f"Failed to save to /mnt/photos/checkpoints/run-3m/plots/games_played_over_time.png: {e}")



if __name__ == "__main__":
    main()