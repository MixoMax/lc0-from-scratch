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



    fig, (ax, hist_ax) = plt.subplots(
        2, 1,
        figsize=(10, 7),
        gridspec_kw={"height_ratios": [3, 1.4]},
        constrained_layout=True,
    )

    low, high = rates.min(), rates.max()
    if low == high:
        # Center a constant speed on the color scale and show one histogram bin.
        padding = max(abs(low) * 0.01, 0.5)
        norm = Normalize(low - padding, high + padding)
        ticks = [low]
        tick_labels = [f"{low:,.2f}"]
        bin_count = 1
    else:
        norm = Normalize(low, high)
        ticks = [low, low + (high - low) / 2, high]
        tick_labels = [
            f"{rate:,.2f} ({percent}%)"
            for rate, percent in zip(ticks, [0, 50, 100])
        ]
        bin_count = min(20, max(2, int(np.ceil(np.sqrt(rates.size)))))

    cmap = plt.get_cmap("viridis")
    line = LineCollection(segments[valid], cmap=cmap, norm=norm, linewidths=2)
    line.set_array(rates)
    ax.add_collection(line)
    ax.autoscale_view()
    ax.set(
        xlabel="Time (hours)",
        ylabel="Games played",
        title="Games played over time",
    )
    ax.grid(alpha=0.25)

    colorbar = fig.colorbar(line, ax=ax, ticks=ticks)
    colorbar.set_label("Games per hour")
    colorbar.ax.set_yticklabels(tick_labels)

    counts, edges = np.histogram(
        rates, bins=bin_count, range=(norm.vmin, norm.vmax)
    )
    centers = (edges[:-1] + edges[1:]) / 2
    hist_ax.bar(
        centers, counts,
        width=np.diff(edges) * 0.95,
        color=cmap(norm(centers)),
    )
    hist_ax.set(xlabel="Games per hour", ylabel="Checkpoint intervals")

    # Label local peaks. Adjacent bins tied at a peak share one range label.
    peaks = []
    i = 0
    while i < counts.size:
        end = i
        while end + 1 < counts.size and counts[end + 1] == counts[i]:
            end += 1
        left = counts[i - 1] if i > 0 else 0
        right = counts[end + 1] if end + 1 < counts.size else 0
        if counts[i] > max(left, right):
            peaks.append((int(counts[i]), i, end))
        i = end + 1

    for count, first, last in sorted(peaks, key=lambda peak: -peak[0])[:3]:
        lower, upper = edges[first], edges[last + 1]
        label = (
            f"{low:,.2f} games/h"
            if low == high
            else f"{lower:,.2f}–{upper:,.2f}\ngames/h"
        )
        hist_ax.annotate(
            label,
            xy=((lower + upper) / 2, count),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    hist_ax.set_ylim(0, counts.max() * 1.45)
    
    try:
        plt.savefig("/mnt/photos/checkpoints/run-3m/plots/games_played_over_time.png", dpi=600)
    except Exception as e:
        print(f"Failed to save to /mnt/photos/checkpoints/run-3m/plots/games_played_over_time.png: {e}")



if __name__ == "__main__":
    main()