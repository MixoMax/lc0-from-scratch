"""Plot estimated active training hours from cumulative games and checkpoint mtimes."""
import argparse
from pathlib import Path
import pickle
import warnings

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from PIL import Image


def fmt_num(value, pos=None):
    for scale, suffix in [(1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if abs(value) >= scale:
            return f"{value / scale:.1f}{suffix}"
    return f"{value:g}"


def read_checkpoints(folder):
    import torch
    from tqdm import tqdm

    rows = []
    for path in tqdm(sorted(folder.iterdir())):
        if not path.is_file() or path.suffix.lower() in {".png", ".webp", ".csv", ".json"}:
            continue
        try:
            state = torch.load(path, weights_only=True, map_location="cpu")
            count = state.get("games") if isinstance(state, dict) else None
            if count is not None:
                rows.append((path.stat().st_mtime, float(count)))
            del state
        except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, ValueError, TypeError) as exc:
            warnings.warn(f"Skipping {path}: {exc}")
    if len(rows) < 2:
        raise ValueError("Need at least two checkpoints with a games count.")
    times, games = np.array(sorted(rows)).T
    return (times - times[0]) / 3600, games


def runs(mask):
    """Half-open runs of consecutive true intervals."""
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def analyze(hours, games, gap_hours=2, spike_factor=5, pauses=None):
    dt, dg = np.diff(hours), np.diff(games)
    if not np.isfinite([hours, games]).all() or (dg < 0).any():
        raise ValueError("Expected finite values and a nondecreasing cumulative game count.")
    if (dt < 0).any() or not (dt > 0).any():
        raise ValueError("Need sorted checkpoints with at least two distinct timestamps.")
    raw = np.divide(dg, dt, out=np.zeros_like(dt, dtype=float), where=dt > 0)
    raw[(dt == 0) & (dg > 0)] = np.inf
    positive = raw[np.isfinite(raw) & (raw > 0)]
    typical = np.median(positive) if positive.size else 0
    burst = (raw > spike_factor * typical) & (raw > 0)
    unreliable = burst.copy()
    # The slow interval immediately before a batch can be an upload delay.
    # Keep its elapsed time, but omit its misleading rate from the statistics.
    for i, j in runs(burst):
        if i and raw[i - 1] < typical * 0.5:
            unreliable[i - 1] = True
        peak = raw[i:j].max()
        label = "identical timestamps" if np.isinf(peak) else f"{peak:,.0f} games/h"
        print(f"Possible upload burst at wall hour {hours[i]:.3f}: {label}")

    if pauses is None:
        # A long interval alone is insufficient evidence of a training stop.
        slow = (raw <= 0.1 * typical) & (dt > 0)
        pauses = []
        for i, j in runs(slow):
            elapsed = hours[j] - hours[i]
            # Test a following batch together with its preceding delay.
            k = j
            while k < len(dt) and burst[k]:
                k += 1
            if k > j and games[k] - games[i] >= 0.5 * typical * (hours[k] - hours[i]):
                unreliable[i:k] = True
                continue
            # Reserve time for any games completed across the gap.
            active = (games[j] - games[i]) / typical if typical else 0
            if elapsed - active >= gap_hours:
                pauses.append((hours[i], hours[j] - active))

    def clock(t):
        return t - sum(np.clip(t - a, 0, b - a) for a, b in pauses)

    excluded = unreliable.copy()
    for a, b in pauses:
        excluded |= (hours[:-1] < b) & (hours[1:] > a)
        print(f"No training: wall hours {a:.2f}–{b:.2f} ({b-a:.2f} h skipped)")
    clean = ~excluded & (dt > 0)
    if not clean.any():
        raise ValueError("No usable training intervals. Check the timestamps and pause settings.")
    return clock, pauses, raw, clean, burst


def plot(hours, games, args):
    clock, pauses, raw, clean, burst = analyze(
        hours, games, args.gap_hours, args.spike_factor, args.pause)
    x = clock(hours)
    rates = raw[clean]
    low, high = rates.min(), rates.max()
    constant = np.isclose(low, high)
    pad = max(0.5, low * 0.01) if constant else 0
    norm = Normalize(low - pad, high + pad)
    cmap = plt.get_cmap("viridis")
    fig, (ax, hist) = plt.subplots(2, 1, figsize=(11, 7.5),
        gridspec_kw={"height_ratios": [3, 1.4]}, constrained_layout=True)

    # All configuration times are wall hours, measured from checkpoint zero.
    l4 = args.l4_at
    if l4 is None and len(pauses) >= 2:
        l4 = pauses[1][1]
    phases = [(0, "RTX 3090", "#F8E2CD"), (args.switch_gpu, "RTX 3060", "#DDEBF7")]
    if l4 is not None:
        phases.append((l4, "L4", "#CDECD9"))
        print(f"L4 starts at wall hour {l4:.2f}")
    for i, (start, name, color) in enumerate(phases):
        stop = phases[i + 1][0] if i + 1 < len(phases) else hours[-1]
        a, b = clock(start), clock(min(stop, hours[-1]))
        if b > a:
            ax.axvspan(a, b, color=color, lw=0, label=name, zorder=0)
            if a > 0:
                ax.axvline(a, color="#536171", ls="--", lw=0.9)

    pts = np.column_stack((x, games))
    segments = np.stack((pts[:-1], pts[1:]), axis=1)
    line = LineCollection(segments[clean], cmap=cmap, norm=norm, linewidths=2.5)
    line.set_array(rates)
    ax.add_collection(line)
    ax.add_collection(LineCollection(segments[~clean], colors="#657080", linewidths=1.6))
    for n, (a, b) in enumerate(pauses):
        t = clock(a)
        ax.axvline(t, color="#526073", ls=":", lw=1.2,
                   label="No training" if n == 0 else None)
        y = np.interp(a, hours, games)
        ax.annotate("•••", (t, y), ha="center", va="center", fontsize=11,
                    color="#344354", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
        right = t > x[-1] * 0.7
        ax.annotate(f"No training\n{b-a:.1f} h skipped", (t, y),
                    xytext=(-10 if right else 10, -38 if right else -13), textcoords="offset points",
                    ha="right" if right else "left", va="top", fontsize=8,
                    bbox=dict(fc="white", alpha=0.88, ec="none"))
    if burst.any():
        idx = [j for i, j in runs(burst)]
        ax.scatter(x[idx], games[idx], marker="D", s=38, c="#D34B26",
                   edgecolors="white", zorder=5, label="Possible upload burst")
        peak = np.argmax(raw)
        if np.isfinite(raw[peak]):
            ax.annotate(f"{fmt_num(raw[peak])} games/h observed", pts[peak+1],
                        xytext=(-10, 10), textcoords="offset points",
                        ha="right" if x[peak+1] > x[-1]*0.5 else "left",
                        color="#9B3217", fontsize=9, bbox=dict(fc="white", ec="none", alpha=.9))
    ax.set(xlim=(0, x[-1]), xlabel="Estimated active training time (hours)",
           ylabel="Games played", title="Games played over time")
    ax.margins(y=0.12)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_num))
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", ncol=3, fontsize=8, framealpha=0.95)
    cb = fig.colorbar(line, ax=ax, ticks=[low] if constant else np.linspace(low, high, 5),
                      format=FuncFormatter(fmt_num))
    cb.set_label("Games per hour")

    bins = 1 if constant else min(20, max(2, int(np.ceil(np.sqrt(len(rates))))))
    counts, edges = np.histogram(rates, bins=bins, range=(norm.vmin, norm.vmax))
    centers = (edges[:-1] + edges[1:]) / 2
    hist.bar(centers, counts, width=np.diff(edges)*.95, color=cmap(norm(centers)))
    hist.set(xlabel="Games per hour", ylabel="Checkpoint intervals", ylim=(0, counts.max()*1.4))
    hist.xaxis.set_major_formatter(FuncFormatter(fmt_num))
    hist.yaxis.set_major_locator(MaxNLocator(integer=True))
    peaks = []
    for count in np.unique(counts[counts > 0])[::-1]:
        for i, j in runs(counts == count):
            if (i and counts[i-1] > count) or (j < bins and counts[j] > count):
                continue
            center = (edges[i] + edges[j]) / 2
            if any(abs(center - p) < .16 * (norm.vmax - norm.vmin) for p in peaks):
                continue
            label = fmt_num(low) if constant else f"{fmt_num(edges[i])}–{fmt_num(edges[j])}"
            hist.annotate(label, (center, count), xytext=(0, 5), textcoords="offset points",
                          ha="center", fontsize=8)
            peaks.append(center)
            if len(peaks) == 3:
                return fig
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--switch-gpu", type=float, default=5, help="Wall hour of RTX 3060 start")
    parser.add_argument("--l4-at", type=float, help="L4 wall hour (default: end of second pause)")
    parser.add_argument("--pause", type=float, nargs=2, action="append", metavar=("START", "END"),
                        help="Replace auto-detection. Repeat for each pause in wall hours.")
    parser.add_argument("--gap-hours", type=float, default=2, help="Minimum inferred idle hours")
    parser.add_argument("--spike-factor", type=float, default=5, help="Multiple of median games/h")
    parser.add_argument("--output", type=Path, default=Path(
        "/mnt/photos/checkpoints/run-3m/plots/games_played_over_time.png"))
    args = parser.parse_args()
    if args.gap_hours <= 0 or args.spike_factor <= 1 or args.switch_gpu < 0:
        parser.error("Use positive gap hours, spike factor > 1 and nonnegative switch time.")
    if args.l4_at is not None and args.l4_at < args.switch_gpu:
        parser.error("L4 must follow the RTX 3060 switch.")
    hours, games = read_checkpoints(args.checkpoint_dir)
    if args.pause:
        args.pause.sort()
        last = 0
        for a, b in args.pause:
            if not last <= a < b <= hours[-1]:
                parser.error("Pauses must be nonoverlapping and within the recorded wall hours.")
            last = b
    fig = plot(hours, games, args)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".pending.png")
    try:
        fig.savefig(pending, dpi=600, facecolor="white", transparent=False)
        with Image.open(pending) as image:
            image.verify()
        pending.replace(output)
        print(f"Saved {output}")
    finally:
        plt.close(fig)
        pending.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
