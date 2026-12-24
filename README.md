# lc0-from-scratch

Single-trainer chess self-play and training engineered for **Google Colab TPU v5e-1 / v6e-1** (pure-JAX backend + OpenMP Fortran self-play + Google Drive checkpointing) as well as NVIDIA GPUs and CPUs (PyTorch backend). Standard chess only; learns solely from self-play.

## Quickstart: Google Colab TPU (v5e-1 / v6e-1)

Open [colab_quickstart.ipynb](colab_quickstart.ipynb) on a TPU runtime, or run:

```bash
./build.sh
python3 -u train.py --tpu-selftest --preset auto --workdir /tmp/lc0_run
python3 -u train.py \
  --preset auto \
  --backend jax \
  --engine fortran \
  --workdir /tmp/lc0_run \
  --gdrive-dir /content/drive/MyDrive/lc0-from-scratch-v2 \
  --mount-gdrive \
  --checkpoint-minutes 10 \
  --log-seconds 30
```

`--preset auto` inspects the TPU via JAX and selects `v5e` (12 blocks x 256, batch 2048, `k_steps=8`) or `v6e` (20 blocks x 256, batch 4096, `k_steps=16`). `--backend auto` selects `jax` on TPU and `torch` on CUDA/CPU.

### TPU Overhaul Architecture (`ChessNetV2`, format 2)

- **Pure-JAX TPU Engine** (`tpu_engine.py`, `network_jax.py`): zero Flax/Optax overhead, native NHWC `int8` input unpacking, BF16 compute with FP32 master weights, AdamW (decoupled weight decay on `ndim >= 2` tensors only), EMA shadow weights (`ema_decay=0.995` with warmup), JIT-fused `k_steps` loop with buffer donation, and async ping-pong leaf evaluation.
- **Residual Trunk**: Pre-activation `RMSNorm2d` + 3x3 convolutions + Squeeze-and-Excitation (`SEBlock`), plus 64-channel MXU-aligned inputs (40 bitboard planes + 12 scaled scalars + 12 zero pad).
- **Heads & Auxiliary Losses**:
  - Policy head: Q/K attention + separate `from` and `to` promotion offsets over 1,880 actions (masked CE on full-search rows).
  - Soft-policy auxiliary head: tempered visit target (`T=4`), weight `0.25`.
  - Value head: Q-mixed WDL cross-entropy (`q_weight=0.3` symmetric ternary blend with completed game outcome).
  - Moves-Left Head (MLH): target `moves_left / 100.0`, Huber loss (`delta=0.5`), weight `0.05`.
- **Fortran OpenMP V2 Self-Play** (`selfplay.py`, `src/`):
  - Multi-leaf batching (`--leaves-per-game`, default `4` on TPU presets), direct NHWC `int8` output buffer (`f_pool_step_slot_nhwc`), Playout Cap Randomization (`--visits`, `--fast-visits`, `--full-prob`), and KataGo forced playouts (`--forced-playouts`).
  - Shared-event slot notification (`notify_slot`) eliminating the legacy 10 ms head-of-line polling stall.
- **Replay Buffer V2** (`replay.py`): stores `q_root` (`float32`), `moves_left` (`uint16`), and `flags` (`uint8`) alongside packed positions, legal actions, visit counts, and WDL outcomes (~1,377 B/row). Seamlessly reads legacy v1 shards and normalizes legacy 5-tuple finished games.
- **Format-2 Checkpoints**: store EMA weights under `"model"` and live weights under `"train_model"`. Both `uci.py` and `checkpoint_probe.py` load format 1 (`latest.pt`) and format 2 checkpoints transparently via `network.load_model_from_checkpoint`.

## Presets

| Preset | Arch | Width x Blocks | Infer Batch | Train Batch | `k_steps` | Visits (Full/Fast, `p_full`) | Leaves/Game | Capacity | LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v5e` | `v2` | 256 x 12 | 1024 | 2048 | 8 | 400 / 64, 0.25 | 4 | 2,000,000 | 1.0e-3 |
| `v6e` | `v2` | 256 x 20 | 2048 | 4096 | 16 | 600 / 100, 0.25 | 4 | 4,000,000 | 1.2e-3 |
| `legacy` | `v1` | 96 x 8 | probe/16 | 512 | 1 | 128 / 128, 1.00 | 1 | 1,000,000 | 0.05 |

## Google Drive Checkpointing (FUSE-Safe)

Pass `--gdrive-dir /content/drive/MyDrive/<run>` (with optional `--mount-gdrive`, `--gdrive-keep N`, `--no-latest-copy`). Directory layout:

```text
<gdrive_dir>/
  checkpoints/
    YYYY-MM-DD_HH-MM_step00001234_a1b2c3d4.pt   # immutable timestamped UTC snapshots
  latest.pt                                      # mirror copy (unless --no-latest-copy)
  latest.json                                    # manifest (filename, sha256, step, rows, replay, utc)
  replay/                                        # content-addressed <sha256> compressed shards
  xla_cache/                                     # persistent JAX XLA compilation cache
```

Safety guarantees:
- **Never saves directly to Drive**: `Store` writes locally to `<workdir>/pending.pt`, hashes SHA-256, then `GoogleDriveRemote` copies in 4 MiB chunks with `flush()` + `os.fsync()`, verifies both file size and read-back SHA-256, writes `latest.json`, updates `latest.pt`, and prunes old snapshots only when `--gdrive-keep > 0`.
- **Resilient recovery**: `download_latest` scans `checkpoints/*.pt` in descending lexicographical order (newest UTC timestamp first), verifies SHA-256 prefix and `torch.load(..., weights_only=True)`, and falls back to the next-newest valid snapshot (or `latest.pt`) if the newest file is truncated or corrupt.
- **Incremental shards & XLA cache**: replay shards skip upload if Drive already holds a matching-size shard; XLA cache syncs from Drive at startup and back to Drive after initial compile and shutdown.

## CLI Reference (`train.py`)

| Flag | Purpose |
|---|---|
| `--preset {auto,v5e,v6e,legacy}` | Select default model and training recipe |
| `--backend {auto,jax,torch}` | Choose pure-JAX TPU engine or PyTorch engine |
| `--engine {auto,fortran,python}` | Choose OpenMP Fortran (`bin/libbb_chess.so`) or Python search |
| `--device {auto,cuda,cpu,tpu}` | Execution device |
| `--dtype {auto,fp32,bf16,fp16}` | Compute precision |
| `--gdrive-dir PATH` | Durable Google Drive checkpoint/replay/XLA-cache store |
| `--mount-gdrive` | Auto-mount `/content/drive` in Colab |
| `--gdrive-keep N` | Retain newest `N` Drive snapshots (`0` keeps all) |
| `--no-latest-copy` | Skip updating `latest.pt` mirror on Drive |
| `--server URL` / `--local-only` | HTTP checkpoint server (`CHECKPOINT_TOKEN`) or local-only mode |
| `--tpu-selftest` | Run JAX/PyTorch parity, round-trip bridge, and TPU MFU benchmarks |
| `--cpu-only-benchmark` | Pure-CPU self-play benchmark with mock evaluator |
| `--arch {v1,v2}` | Override architecture on a new run |
| `--width`, `--blocks`, `--batch` | Override trunk size and power-of-two batch size |
| `--visits`, `--fast-visits`, `--full-prob` | Full/fast MCTS visit budgets and full-search probability |
| `--forced-playouts`, `--leaves-per-game` | Forced playout coefficient `k` and parallel leaves per game |
| `--q-weight`, `--k-steps`, `--ema-decay`, `--weight-decay` | Q-mixing weight, fused JAX steps, EMA decay, decoupled WD |
| `--seconds`, `--max-steps`, `--checkpoint-minutes`, `--log-seconds` | Wall-time budget, step stop, save/log cadence |

## Legacy GPU / HTTP Checkpoint Server

The existing HTTP server workflow remains fully supported:

```bash
# On persistent host
python3 -m pip install -r requirements-server.txt
export CHECKPOINT_TOKEN="$(cat checkpoint.token)"
export CHECKPOINT_DIR=/mnt/checkpoints/chess-zero
python -m uvicorn server:app --host 127.0.0.1 --port 8000 --workers 1

# On GPU host
python3 -m pip install -r requirements.txt
export CHECKPOINT_URL=https://chkpt.linush.org
export CHECKPOINT_TOKEN="<token>"
python3 -u train.py --preset legacy --device cuda --seconds 3300
```

## Reading Training Logs

Every `--log-seconds` (default 30 s), `train.py` prints one JSON line:

| Field | Meaning |
|---|---|
| `searches_s`, `leaves_s` | End-to-end MCTS simulations and neural leaf evaluations per second |
| `mean_infer_batch`, `actor_wait_pct` | Batch fullness and main-thread wait for self-play slots |
| `new_rows_s`, `games_h`, `train_rows_s`, `step` | Self-play data generation and optimizer throughput |
| `tflops`, `mfu_pct` | Achieved TFLOP/s and Model FLOPs Utilization (JAX TPU backend) |
| `loss`, `pol_loss`, `soft_pol_loss`, `val_loss`, `mlh_loss` | Total and per-head training losses (JAX TPU backend) |
| `grad_norm`, `lr`, `skipped` | Gradient norm, current learning rate, and nonfinite skipped steps |
| `gpu_busy_pct` | Mean NVML GPU busy percentage (CUDA backend) |
| `checkpoint` line | Completed snapshot step, rows, short SHA-256, payload MiB, and elapsed time |

## UCI and Checkpoint Probing

Both tools support format-1 and format-2 checkpoints seamlessly:

```bash
python3 checkpoint_probe.py latest.pt --visits 64 --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
python3 uci.py path/to/checkpoint.pt --device cpu --x-visits 128
```
