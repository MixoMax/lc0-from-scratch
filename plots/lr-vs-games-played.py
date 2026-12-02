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
        lr = state.get("optimizer", {}).get("param_groups", [{}])[0].get("lr")
        games = state.get("games")
        if lr is not None and games is not None:
            values.append((games, lr))

    values.sort(key=lambda x: x[0])
    games, lrs = zip(*values)

    plt.plot(games, lrs)
    plt.xlabel("Games Played")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate vs Games Played")
    plt.grid()
    plt.savefig("lr_vs_games_played.png", dpi=600)

    try:
        plt.savefig("/mnt/photos/checkpoints/run-3m/plots/lr_vs_games_played.png", dpi=600)
    except Exception as e:
        print(f"Failed to save to /mnt/photos/checkpoints/run-3m/plots/lr_vs_games_played.png: {e}")

if __name__ == "__main__":
    main()