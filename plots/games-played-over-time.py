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

def fmt_num(value):
    # format to maximum 1 decimal place with K, M, B suffixes
    if value >= 1e9:
        return f"{value / 1e9:.1f}B"
    elif value >= 1e6:
        return f"{value / 1e6:.1f}M"
    elif value >= 1e3:
        return f"{value / 1e3:.1f}K"
    else:
        return f"{value:.1f}"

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
    if len(values) < 2:
        raise ValueError("Need at least two checkpoints with a games count.")

    # Each entry is (games, timestamp). Sort by timestamp to measure speed.
    values.sort(key=lambda entry: entry[1])
    games = np.array([float(count) for count, _ in values])
    timestamps = np.array([timestamp for _, timestamp in values])
    hours = (timestamps - timestamps[0]) / 3600.0

    # Each segment connects two consecutive checkpoints on the plot.
    points = np.column_stack((hours, games))
    segments = np.stack((points[:-1], points[1:]), axis=1)

    elapsed_hours = np.diff(hours)
    valid = elapsed_hours > 0
    if not valid.any():
        raise ValueError("Need at least two distinct checkpoint timestamps.")

    rates = np.diff(games)[valid] / elapsed_hours[valid]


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
        tick_labels = [f"{fmt_num(low)} (100%)"]
        bin_count = 1
    else:
        norm = Normalize(low, high)
        ticks = [low, low + (high - low) / 2, high]
        tick_labels = [
            f"{fmt_num(rate)} ({percent}%)"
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
        # Approximate transition times, in hours from the first checkpoint.
    switch_gpu, pause, resume = 5.0, 29.0, 68.0
    end_hour = float(hours[-1])

    phases = [
        (0.0,        switch_gpu, "RTX 3090",    "#F8E2CD"),
        (switch_gpu, pause,      "RTX 3060",    "#DDEBF7"),
        (pause,      resume,     "No training", "#ECECEC"),
        (resume,     end_hour,   "RTX 3060",    "#DDEBF7"),
    ]

    seen = set()
    for start, stop, label, color in phases:
        stop = min(stop, end_hour)
        if start >= stop:
            continue

        ax.axvspan(
            start, stop,
            facecolor=color,
            edgecolor="none",
            zorder=0,
            label=label if label not in seen else "_nolegend_",
        )
        seen.add(label)

    for boundary in (switch_gpu, pause, resume):
        if boundary < end_hour:
            ax.axvline(
                boundary,
                color="#555555",
                linewidth=0.9,
                linestyle=(0, (3, 3)),
                alpha=0.7,
                zorder=1.8,
            )

    ax.set_xlim(0, end_hour)
    ax.legend(loc="upper left", ncol=3, fontsize=9, framealpha=0.95)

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
        lower_fmt = fmt_num(lower)
        upper_fmt = fmt_num(upper)
        label = (
            f"{lower_fmt} games/h"
            if lower == upper
            else f"{lower_fmt}–{upper_fmt}\ngames/h"
        )
        print(label)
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
        from PIL import Image
        output = Path("/mnt/photos/checkpoints/run-3m/plots/games_played_over_time.png")
        pending = output.with_suffix(".pending.png")

        fig.savefig(pending, dpi=600, facecolor="white", transparent=False)

        with Image.open(pending) as image:
            image.verify()  # Check PNG integrity before replacing the previous plot.

        pending.replace(output)
        print(f"Saved {output}")
    except Exception as e:
        print(f"Failed to save to /mnt/photos/checkpoints/run-3m/plots/games_played_over_time.png: {e}")



if __name__ == "__main__":
    main()