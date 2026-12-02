import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
import os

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



    plt.plot(times, games)
    plt.xlabel("Time (hours)")
    plt.ylabel("Games Played")
    plt.title("Games Played Over Time")
    plt.grid()
    
    try:
        plt.savefig("/mnt/photos/checkpoints/run-3m/plots/games_played_over_time.png", dpi=600)
    except Exception as e:
        print(f"Failed to save to /mnt/photos/checkpoints/run-3m/plots/games_played_over_time.png: {e}")



if __name__ == "__main__":
    main()