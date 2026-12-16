"""Plot games per active training hour from cumulative games and checkpoint mtimes."""
import argparse
from pathlib import Path
import pickle
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image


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
    clock, pauses, raw, clean, _ = analyze(
        hours, games, args.gap_hours, args.spike_factor, args.pause)
    active = clock(hours)
    # Each measured rate belongs at the midpoint of its checkpoint interval.
    # Join the reliable samples across discarded upload artifacts.
    mid = ((active[:-1] + active[1:]) / 2)[clean]
    rates = raw[clean]
    end = active[-1]
    l4 = args.l4_at
    if l4 is None and len(pauses) >= 2:
        l4 = pauses[1][1]
    switch = min(clock(args.switch_gpu), end)
    start_l4 = end if l4 is None else min(clock(l4), end)
    if start_l4 < switch:
        raise ValueError("Check the inferred GPU order or specify --l4-at in wall hours.")
    phases = [
        (0, switch, "RTX 3090", "#C65B12"),
        (switch, start_l4, "RTX 3060", "#2362AF"),
        (start_l4, end, "L4", "#008364"),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    for left, right, name, color in phases:
        if right <= left:
            continue
        # Both adjoining colors share the same interpolated boundary point.
        x = np.r_[left, mid[(mid > left) & (mid < right)], right]
        ax.plot(x, np.interp(x, mid, rates), color=color, label=name,
                lw=1.65, solid_capstyle="round", solid_joinstyle="round")
    ax.set(xlim=(0, end), xlabel="Active training time (hours)", ylabel="Games per hour")
    ax.set_title("Training speed by GPU", loc="left", weight="bold", pad=16)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=3, frameon=False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 100 else f"{v:g}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E4E9EF", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.1)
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
        "/mnt/photos/checkpoints/run-3m/plots/games_per_hour.png"))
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
