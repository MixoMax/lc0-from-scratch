"""AlphaZero-style chess self-play and training. Run python train.py --help."""

from collections import deque
import argparse
import json
import os
import signal
import threading
import time
from pathlib import Path

from hardware import PRESETS, detect_tpu_profile
from status import format_duration, log_status, status_phase

RECIPE = PRESETS["legacy"].copy()

_CLI_TO_CFG = {
    "arch": "arch",
    "width": "width",
    "blocks": "blocks",
    "batch": "batch",
    "visits": "visits",
    "fast_visits": "fast_visits",
    "full_prob": "full_prob",
    "forced_playouts": "forced_playouts_k",
    "leaves_per_game": "leaves_per_game",
    "q_weight": "q_weight",
    "k_steps": "k_steps",
    "ema_decay": "ema_decay",
    "weight_decay": "weight_decay",
    "plies": "plies",
    "capacity": "capacity",
    "warm_rows": "warm_rows",
    "reuse": "reuse",
    "seed": "seed",
    "lr": "lr",
    "decay_steps": "decay_steps",
}

_MUTABLE_ON_RESUME = {
    "visits",
    "fast_visits",
    "full_prob",
    "forced_playouts_k",
    "leaves_per_game",
    "k_steps",
    "plies",
    "capacity",
    "infer_batch",
    "n_slots",
    "games_per_actor",
}


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--server",
        default=os.getenv("CHECKPOINT_URL"),
        help="HTTPS base URL of the persistent store",
    )
    p.add_argument("--local-only", action="store_true", help="explicitly use only the workdir")
    p.add_argument(
        "--gdrive-dir",
        type=Path,
        help="Google Drive directory for persistent checkpoints, replay shards, and XLA cache",
    )
    p.add_argument(
        "--mount-gdrive",
        action="store_true",
        help="automatically mount Google Drive in Colab before opening --gdrive-dir",
    )
    p.add_argument(
        "--gdrive-keep",
        type=int,
        default=0,
        help="number of timestamped Drive checkpoints to retain (0 keeps all)",
    )
    p.add_argument(
        "--no-latest-copy",
        action="store_true",
        help="skip updating the latest.pt mirror copy on Google Drive",
    )
    p.add_argument(
        "--cpu-only-benchmark",
        action="store_true",
        help="benchmark pure CPU self-play with a mock evaluator (skips accelerator, replay, and checkpoints)",
    )
    p.add_argument(
        "--tpu-selftest",
        action="store_true",
        help="run JAX/PyTorch parity checks and TPU inference/training MFU benchmarks, then exit",
    )
    p.add_argument(
        "--preset",
        choices=["auto", "v5e", "v6e", "legacy"],
        default="auto",
        help="model and training hyperparameter preset (auto picks v5e/v6e on TPU, legacy otherwise)",
    )
    p.add_argument(
        "--backend",
        choices=["auto", "jax", "torch"],
        default="auto",
        help="training/inference backend (auto uses jax on TPU, torch otherwise)",
    )
    p.add_argument(
        "--engine",
        choices=["auto", "fortran", "python"],
        default="auto",
        help="self-play engine backend (auto uses Fortran bin/libbb_chess.so when built)",
    )
    p.add_argument(
        "--threads",
        type=int,
        help="OpenMP threads for Fortran self-play (default uses CPU quota)",
    )
    p.add_argument("--workdir", type=Path, default=Path("run"))
    p.add_argument("--device", choices=["auto", "cuda", "cpu", "tpu"], default="auto")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument(
        "--seconds", type=float, help="wall-time budget for this invocation including startup"
    )
    p.add_argument(
        "--max-steps", type=int, help="absolute optimizer step at which to save and exit"
    )
    p.add_argument("--checkpoint-minutes", type=float, default=15)
    p.add_argument("--log-seconds", type=float, default=30)
    p.add_argument(
        "--gather-ms", type=float, default=1.5, help="maximum wait to coalesce ready actor batches"
    )
    p.add_argument(
        "--tune-seconds",
        type=float,
        default=5,
        help="end-to-end trial duration per actor layout; zero skips",
    )
    p.add_argument(
        "--actors", type=int, help="CPU search processes/slots (default uses preset or CPU quota)"
    )
    p.add_argument("--games-per-actor", type=int, help="concurrent games in each search slot")
    p.add_argument(
        "--inference-batch", type=int, help="cap on evaluator batch (default uses preset/probe)"
    )
    p.add_argument(
        "--infer-mode",
        choices=["auto", "bf16", "winograd", "int8", "winograd-int8"],
        default="auto",
        help="JAX v2 TPU inference kernel mode (auto picks winograd-int8 on TPU, bf16 on CPU)",
    )
    p.add_argument(
        "--resign-threshold",
        type=float,
        default=-0.96,
        help="v2 Fortran self-play resignation Q threshold (<= -1.5 disables)",
    )
    p.add_argument(
        "--resign-disable-prob",
        type=float,
        default=0.15,
        help="fraction of v2 self-play games with resignation and draw adjudication disabled",
    )
    p.add_argument(
        "--draw-adj-ply",
        type=int,
        default=100,
        help="minimum ply for v2 self-play draw adjudication (0 disables)",
    )
    p.add_argument(
        "--eval-cache-mb",
        type=int,
        default=32,
        help="per-pool Fortran NN eval transposition cache size in MiB (0 disables)",
    )
    p.add_argument("--microbatch", type=int, help="training microbatch (default benchmarks GPU)")

    # Architecture and learning flags (override preset on new runs).
    p.add_argument("--arch", choices=["v1", "v2"], help="network architecture (restored on resume)")
    p.add_argument("--width", type=int, help="residual trunk width")
    p.add_argument("--blocks", type=int, help="number of residual blocks")
    p.add_argument("--batch", type=int, help="optimizer batch size (power of two)")
    p.add_argument("--visits", type=int, help="full-search root visits per move (<=32000)")
    p.add_argument("--fast-visits", type=int, help="fast-search root visits per move (<=32000)")
    p.add_argument("--full-prob", type=float, help="probability of a full search per move (0..1)")
    p.add_argument("--forced-playouts", type=float, help="KataGo forced playouts coefficient k")
    p.add_argument("--leaves-per-game", type=int, help="parallel leaves gathered per game")
    p.add_argument("--q-weight", type=float, help="Q-value blend weight for WDL target (0..1)")
    p.add_argument("--k-steps", type=int, help="JAX JIT-fused optimizer steps per dispatch")
    p.add_argument("--ema-decay", type=float, help="EMA shadow model decay rate (0 disables)")
    p.add_argument("--weight-decay", type=float, help="decoupled AdamW/SGD weight decay")
    p.add_argument("--plies", type=int, help="maximum searched plies per self-play game")
    p.add_argument("--capacity", type=int, help="replay ring buffer capacity in rows")
    p.add_argument("--warm-rows", type=int, help="minimum replay rows before training starts")
    p.add_argument("--reuse", type=int, help="training presentations funded per new game row")
    p.add_argument("--seed", type=int, help="base RNG seed")
    p.add_argument("--lr", type=float, help="peak learning rate after 100 warmup steps")
    p.add_argument("--decay-steps", type=int, help="cosine decay horizon in optimizer steps")

    args = p.parse_args()
    if (
        not args.cpu_only_benchmark
        and not args.tpu_selftest
        and not args.local_only
        and not args.gdrive_dir
        and not args.server
    ):
        p.error("set CHECKPOINT_URL or pass --server, --gdrive-dir, or --local-only")
    if args.cpu_only_benchmark and args.max_steps is not None:
        p.error("--max-steps cannot be used with --cpu-only-benchmark")
    if args.gdrive_keep < 0:
        p.error("--gdrive-keep must be nonnegative")
    if args.mount_gdrive and not args.gdrive_dir:
        p.error("--mount-gdrive requires --gdrive-dir")
    for k in (
        "seconds",
        "checkpoint_minutes",
        "log_seconds",
        "actors",
        "games_per_actor",
        "inference_batch",
        "microbatch",
        "threads",
    ):
        if getattr(args, k) is not None and getattr(args, k) <= 0:
            p.error(f"{k} must be positive")
    if args.gather_ms < 0 or args.tune_seconds < 0:
        p.error("gather-ms and tune-seconds must be nonnegative")
    return args


def resolve_backend_and_preset(args):
    if args.cpu_only_benchmark:
        return "cpu", "torch", ("legacy" if args.preset == "auto" else args.preset)

    tpu_info = None
    should_probe_tpu = (
        args.device in ("auto", "tpu")
        and (args.tpu_selftest or args.backend != "torch")
        and (
            args.device == "auto"
            or args.backend == "auto"
            or args.preset == "auto"
            or args.tpu_selftest
        )
    )
    if should_probe_tpu:
        with status_phase("hardware", "probing TPU / JAX devices") as ph:
            tpu_info = detect_tpu_profile()
            if tpu_info is not None:
                ph.done_detail = (
                    f"{tpu_info['device_count']}x {tpu_info['device_kind']} "
                    f"-> preset={tpu_info['preset']}"
                )
            else:
                ph.done_detail = "no TPU detected"

    if args.tpu_selftest:
        device_name = "tpu" if (args.device == "auto" and tpu_info) else args.device
        backend = "jax"
    elif args.device == "auto":
        if args.backend == "jax" or tpu_info is not None:
            device_name = "tpu"
        else:
            with status_phase("hardware", "probing PyTorch / CUDA device") as ph:
                import torch

                device_name = "cuda" if torch.cuda.is_available() else "cpu"
                ph.done_detail = f"device={device_name}"
    else:
        device_name = args.device

    if args.backend == "auto":
        backend = "jax" if device_name == "tpu" else "torch"
    else:
        backend = args.backend

    if args.preset == "auto":
        if tpu_info is not None and (backend == "jax" or device_name == "tpu"):
            preset_name = tpu_info["preset"]
        elif backend == "jax" or device_name == "tpu":
            preset_name = "v5e"
        else:
            preset_name = "legacy"
    else:
        preset_name = args.preset

    return device_name, backend, preset_name


def recipe(args, state, preset_name="legacy"):
    if state:
        cfg = state["config"].copy()
        cfg.setdefault("arch", "v2" if state.get("format") == 2 else "v1")
    else:
        cfg = PRESETS[preset_name].copy()

    if not state and preset_name == "legacy" and args.arch == "v2":
        # Avoid applying legacy SGD defaults (lr=0.05) when explicitly opting into v2 AdamW.
        if args.lr is None:
            cfg["lr"] = 1e-3
        if args.ema_decay is None:
            cfg["ema_decay"] = 0.995
        if args.q_weight is None:
            cfg["q_weight"] = 0.3

    for cli_name, cfg_key in _CLI_TO_CFG.items():
        value = getattr(args, cli_name)
        if value is not None:
            if state and cfg.get(cfg_key) != value and cfg_key not in _MUTABLE_ON_RESUME:
                raise ValueError(
                    f"--{cli_name.replace('_', '-')} changes a saved learning setting "
                    f"({cfg.get(cfg_key)}); use a separate store for a new run"
                )
            cfg[cfg_key] = value

    # Fill backward-compatible defaults for legacy checkpoints or partial presets.
    cfg.setdefault("arch", "v1")
    cfg.setdefault("fast_visits", cfg["visits"])
    cfg.setdefault("full_prob", 1.0)
    cfg.setdefault("forced_playouts_k", 0.0)
    cfg.setdefault("leaves_per_game", 1)
    cfg.setdefault("q_weight", 0.3 if cfg["arch"] == "v2" else 0.0)
    cfg.setdefault("k_steps", 8 if cfg["arch"] == "v2" else 1)
    cfg.setdefault("ema_decay", 0.995 if cfg["arch"] == "v2" else 0.0)
    cfg.setdefault("weight_decay", 1e-4)

    for key in ("width", "blocks", "batch", "visits", "fast_visits", "plies", "capacity", "warm_rows", "reuse", "decay_steps", "leaves_per_game", "k_steps"):
        if cfg[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if cfg["seed"] < 0 or cfg["lr"] <= 0:
        raise ValueError("seed must be nonnegative and lr must be positive")
    if cfg["warm_rows"] > cfg["capacity"]:
        raise ValueError("warm-rows must fit replay capacity")
    if cfg["batch"] & (cfg["batch"] - 1):
        raise ValueError("batch must be a power of two")
    if cfg["visits"] > 32000 or cfg["fast_visits"] > 32000:
        raise ValueError("visits and fast-visits must be <= 32000")
    if not (0.0 <= cfg["full_prob"] <= 1.0):
        raise ValueError("full-prob must be in [0, 1]")
    if cfg["forced_playouts_k"] < 0.0:
        raise ValueError("forced-playouts must be nonnegative")
    if not (0.0 <= cfg["q_weight"] <= 1.0):
        raise ValueError("q-weight must be in [0, 1]")
    if not (0.0 <= cfg["ema_decay"] < 1.0):
        raise ValueError("ema-decay must be in [0, 1)")
    if cfg["weight_decay"] < 0.0:
        raise ValueError("weight-decay must be nonnegative")
    return cfg


def make_remote(args):
    from checkpoints import GoogleDriveRemote, Remote

    if args.gdrive_dir is not None:
        return GoogleDriveRemote(
            args.gdrive_dir,
            keep=args.gdrive_keep,
            mirror_latest=not args.no_latest_copy,
            auto_mount=args.mount_gdrive,
        )
    if args.local_only:
        return None
    return Remote(args.server, os.getenv("CHECKPOINT_TOKEN"))


def make_actors(
    engine,
    n,
    games,
    cfg,
    seeds,
    threads,
    nhwc_mode=False,
    v2=False,
    v2_options=None,
):
    from selfplay import Actors, FortranActors

    with status_phase(
        "actors",
        f"starting {engine} self-play actors (slots={n}, games/slot={games}, threads={threads})",
    ):
        if engine == "fortran":
            opts = v2_options or {}
            return FortranActors(
                n,
                games,
                cfg,
                seeds,
                threads=threads,
                leaves_per_game=int(cfg.get("leaves_per_game", 1)),
                fast_visits=cfg.get("fast_visits"),
                full_prob=float(cfg.get("full_prob", 1.0)),
                forced_playouts_k=float(cfg.get("forced_playouts_k", 0.0)),
                nhwc_mode=nhwc_mode,
                v2=v2,
                **opts,
            )
        return Actors(n, games, cfg, seeds)


def tune_search(args, cfg, evaluator, n, games, cap, stop, deadline, enabled=True, engine="python", threads=1):
    if not enabled or not args.tune_seconds or (args.actors and args.games_per_actor):
        return n, games
    import numpy as np

    layouts = [(n, games)]
    if not args.games_per_actor:
        layouts.append((n, max(16 if engine == "fortran" else 1, games // 2)))
    if not args.actors and engine == "python":
        fewer = max(1, n // 2)
        layouts.append((fewer, games if args.games_per_actor else min(256, n * games // fewer)))
    unique_layouts = list(dict.fromkeys(layouts))
    best, best_rate = layouts[0], 0.0
    v2 = cfg.get("arch", "v1") == "v2"
    with status_phase(
        "tune",
        f"tuning actor layout ({len(unique_layouts)} candidate layouts, {args.tune_seconds}s each)",
    ) as ph:
        for workers, slots in unique_layouts:
            if stop.is_set() or time.monotonic() >= deadline:
                break
            log_status(
                "tune", f"benchmarking layout actors={workers}, games_per_actor={slots}..."
            )
            seeds = np.random.default_rng(cfg["seed"]).integers(2**63, size=workers, dtype=np.int64)
            pool = make_actors(engine, workers, slots, cfg, seeds, threads, nhwc_mode=False, v2=v2)
            try:
                seen = set()
                warm_start = None
                searches = leaves = 0
                while not stop.is_set() and time.monotonic() < deadline:
                    pool.check()
                    msgs = pool.collect(cap, args.gather_ms, 0.05)
                    if msgs:
                        evaluator.serve(pool, msgs)
                        seen.update(m[0] for m in msgs)
                    now = time.monotonic()
                    if len(seen) == workers and warm_start is None:
                        warm_start = now
                    if warm_start is None or now - warm_start < 1:
                        continue
                    searches += sum(m[2] for m in msgs)
                    leaves += len(msgs) * getattr(pool, "rows_per_slot", slots)
                    interval = now - warm_start - 1
                    if interval >= args.tune_seconds:
                        rate = searches / interval
                        leaf_rate = leaves / interval
                        print(
                            f"selfplay_probe actors={workers} games_per_actor={slots} "
                            f"real_searches_s={rate:.1f} leaves_s={leaf_rate:.1f}",
                            flush=True,
                        )
                        if rate > best_rate:
                            best, best_rate = (workers, slots), rate
                        break
            finally:
                pool.close()
        evaluator.reset_stats()
        ph.done_detail = (
            f"actors={best[0]}, games_per_actor={best[1]}, {best_rate:.1f} searches/s"
        )
    print(
        f"selected actors={best[0]} games_per_actor={best[1]} measured_searches_s={best_rate:.1f}",
        flush=True,
    )
    return best


def run_jax_tpu_loop(args, cfg, state, store, started, stop, engine, threads):
    import numpy as np

    from checkpoints import GoogleDriveRemote
    from network_jax import estimate_flops_per_pos, fwd_flops_per_pos
    from selfplay import unpack_states_nhwc
    from tpu_engine import BatchPrefetcher, JAXEvaluator, JAXTrainer, configure_tpu_jax

    is_drive = isinstance(store.remote, GoogleDriveRemote)
    cache_dir = Path(args.workdir) / "xla_cache"
    if is_drive:
        store.remote.sync_xla_cache_from_drive(cache_dir)

    device, compute_dtype, profile = configure_tpu_jax(
        args.workdir, args.dtype, device_name=args.device
    )
    trainer = JAXTrainer(cfg, state, store, device, compute_dtype, profile)
    del state

    infer_cap = int(args.inference_batch or cfg.get("infer_batch", 2048))
    n_slots = int(args.actors or max(4, cfg.get("n_slots", 4)))
    lpg = int(cfg.get("leaves_per_game", 4))
    cfg_games = int(cfg.get("games_per_actor", 256))
    if args.games_per_actor is not None:
        games = int(args.games_per_actor)
    elif cfg_games * lpg == infer_cap:
        games = cfg_games
    else:
        games = max(1, infer_cap // lpg)
    key_size = cfg.get("key_size")
    se_channels = cfg.get("se_channels")
    est_fwd_flops = fwd_flops_per_pos(cfg["width"], cfg["blocks"], key_size, se_channels)
    est_train_flops = estimate_flops_per_pos(
        cfg["width"], cfg["blocks"], key_size, se_channels, train=True
    )

    # Packed (B, 332) uint8 states cut H2D transfer 12.3x and eliminate CPU unpack.
    use_nhwc = False
    evaluator = JAXEvaluator(
        trainer.ema_params,
        compute_dtype,
        infer_cap,
        infer_mode=args.infer_mode,
        device=device,
        packed_input=(not use_nhwc),
    )
    actors = prefetcher = None
    replay_lock = threading.Lock()
    xla_synced_after_compile = False
    in_flight = deque()
    max_in_flight = min(2, max(1, n_slots - 1))
    v2_options = (
        {
            "fast_early_stop": True,
            "single_move_skip": True,
            "resign_threshold": float(args.resign_threshold),
            "resign_disable_prob": float(args.resign_disable_prob),
            "draw_adj_ply": int(args.draw_adj_ply),
            "eval_cache_mb": int(args.eval_cache_mb),
        }
        if engine == "fortran"
        else None
    )

    print(
        f"start backend=jax device={device} tier={profile['tier']} dtype={compute_dtype} "
        f"infer_mode={evaluator.infer_mode} packed_h2d={not use_nhwc} "
        f"step={trainer.step} games={trainer.completed} replay={trainer.replay_len} "
        f"parameters={trainer.param_count} engine={engine} threads={threads} "
        f"slots={n_slots} games/slot={games} leaves/game={lpg} infer_cap={infer_cap} "
        f"k_steps={trainer.k_steps} recipe={json.dumps(cfg, sort_keys=True)}",
        flush=True,
    )

    try:
        seeds = trainer.rng.integers(2**63, size=n_slots, dtype=np.int64)
        actors = make_actors(
            engine,
            n_slots,
            games,
            cfg,
            seeds,
            threads,
            nhwc_mode=use_nhwc,
            v2=True,
            v2_options=v2_options,
        )
        prefetcher = BatchPrefetcher(
            trainer.replay,
            trainer.rng,
            cfg["batch"],
            trainer.k_steps,
            unpack_fn=unpack_states_nhwc,
            lock=replay_lock,
            min_rows=cfg["warm_rows"],
            device=device,
            pack_on_tpu=True,
        ).start()

        log_status(
            "startup",
            f"ready; entering JAX/TPU training loop "
            f"(total startup: {format_duration(time.monotonic() - started)})",
        )
        last_log = time.monotonic()
        searched = leaves = batches = updates = 0
        infer_s = learn_s = idle_s = 0.0
        last_rows = trainer.total_rows
        last_games = trainer.completed
        last_metrics = None

        while not stop.is_set():
            now = time.monotonic()
            if (args.seconds and now - started >= args.seconds) or (
                args.max_steps is not None and trainer.step >= args.max_steps
            ):
                break
            actors.check()
            trainer.poll()
            trainer.maybe_save(now, args.checkpoint_minutes, lock=replay_lock)

            if len(in_flight) >= max_in_flight:
                t_fin = time.monotonic()
                evaluator.finish(in_flight.popleft(), actors)
                infer_s += time.monotonic() - t_fin

            if not in_flight:
                wait_s = 0.05
            elif trainer.can_train:
                wait_s = 0.0
            else:
                wait_s = 0.0 if evaluator.is_ready(in_flight[0]) else 0.001

            t = time.monotonic()
            msgs = actors.collect(infer_cap, 0.0, wait_s)
            idle_s += time.monotonic() - t

            for slot_idx, widest, simulations, finished in msgs:
                xs, ids, _ = actors.views[slot_idx]
                t_sub = time.monotonic()
                new_pending = evaluator.submit(slot_idx, xs, ids, widest=widest)
                infer_s += time.monotonic() - t_sub
                in_flight.append(new_pending)
                while len(in_flight) >= max_in_flight:
                    t_fin = time.monotonic()
                    evaluator.finish(in_flight.popleft(), actors)
                    infer_s += time.monotonic() - t_fin
                rows_n = xs.shape[0]
                batches += max(1, (rows_n + infer_cap - 1) // infer_cap)
                leaves += rows_n
                searched += simulations
                if finished:
                    with replay_lock:
                        trainer.ingest(finished)

            if not msgs and in_flight and (evaluator.is_ready(in_flight[0]) or trainer.can_train):
                t_fin = time.monotonic()
                evaluator.finish(in_flight.popleft(), actors)
                infer_s += time.monotonic() - t_fin

            if trainer.can_train:
                while in_flight:
                    t_fin = time.monotonic()
                    evaluator.finish(in_flight.popleft(), actors)
                    infer_s += time.monotonic() - t_fin
                t_tr = time.monotonic()
                super_batch = prefetcher.get()
                metrics = trainer.train_k_steps(super_batch)
                learn_s += time.monotonic() - t_tr
                advanced = int(metrics.get("advanced", 0))
                updates += advanced
                last_metrics = metrics
                if advanced > 0:
                    evaluator.sync_weights(trainer.ema_params)
                    if hasattr(actors, "bump_eval_gen"):
                        actors.bump_eval_gen()
                if is_drive and not xla_synced_after_compile:
                    store.remote.sync_xla_cache_to_drive(cache_dir)
                    xla_synced_after_compile = True

            elapsed = time.monotonic() - last_log
            if elapsed >= args.log_seconds:
                train_flops = updates * cfg["batch"] * est_train_flops
                infer_flops = leaves * est_fwd_flops
                tflops = (train_flops + infer_flops) / max(elapsed, 1e-9) / 1e12
                mfu_pct = 100.0 * tflops / max(profile["peak_tflops"], 1e-6)
                stats = {
                    "step": trainer.step,
                    "games": trainer.completed,
                    "capped_games": trainer.capped,
                    "replay": trainer.replay_len,
                    "credit": trainer.credit,
                    "searches_s": round(searched / elapsed, 1),
                    "leaves_s": round(leaves / elapsed, 1),
                    "mean_infer_batch": round(leaves / max(1, batches), 1),
                    "games_h": round((trainer.completed - last_games) * 3600 / elapsed, 1),
                    "new_rows_s": round((trainer.total_rows - last_rows) / elapsed, 1),
                    "train_rows_s": round(updates * cfg["batch"] / elapsed, 1),
                    "infer_wall_pct": round(100 * infer_s / elapsed, 1),
                    "train_wall_pct": round(100 * learn_s / elapsed, 1),
                    "actor_wait_pct": round(100 * idle_s / elapsed, 1),
                    "tflops": round(tflops, 2),
                    "mfu_pct": round(mfu_pct, 1),
                }
                if last_metrics is not None:
                    for key in ("loss", "pol_loss", "soft_pol_loss", "val_loss", "mlh_loss", "grad_norm", "lr"):
                        if key in last_metrics:
                            stats[key] = round(last_metrics[key], 6 if key == "lr" else 4)
                    if "skipped" in last_metrics:
                        stats["skipped"] = int(round(last_metrics["skipped"]))
                print(json.dumps(stats), flush=True)
                searched = leaves = batches = updates = 0
                infer_s = learn_s = idle_s = 0.0
                last_rows, last_games, last_log = (
                    trainer.total_rows,
                    trainer.completed,
                    time.monotonic(),
                )

        while in_flight:
            evaluator.finish(in_flight.popleft(), actors)
        if prefetcher is not None:
            prefetcher.stop()
            prefetcher = None
        if actors is not None:
            actors.close()
            actors = None
        trainer.poll(wait=True)
        trainer.save(lock=replay_lock)
        trainer.poll(wait=True)
        if is_drive:
            store.remote.sync_xla_cache_to_drive(cache_dir)
        print(
            f"finished at step={trainer.step} games={trainer.completed} rows={trainer.total_rows}",
            flush=True,
        )
    finally:
        while in_flight and actors is not None:
            try:
                evaluator.finish(in_flight.popleft(), actors)
            except Exception:
                pass
        if prefetcher is not None:
            prefetcher.stop()
        if actors is not None:
            actors.close()
        evaluator.close()
        trainer.close()


def main():
    started = time.monotonic()
    args = arguments()
    # Spawned actors only import NumPy and chess; each uses one CPU thread.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    # Prevent PyTorch 2.5+ from autoloading torch_tpu (PrivateUse1) during CPU checkpoint I/O
    # or parity checks, which otherwise competes with JAX / torch_xla for libtpu.so.
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    log_status("startup", "starting lc0-from-scratch training...")

    import numpy as np

    from hardware import host_limits
    from selfplay import fortran_available

    device_name, backend, preset_name = resolve_backend_and_preset(args)

    if args.tpu_selftest:
        from tpu_engine import run_tpu_selftest

        cfg = recipe(args, None, preset_name=preset_name)
        run_tpu_selftest(args, cfg)
        return

    engine = ("fortran" if fortran_available() else "python") if args.engine == "auto" else args.engine
    if engine == "fortran" and not fortran_available():
        raise FileNotFoundError(
            "Fortran engine requested but bin/libbb_chess.so was not found; run ./build.sh"
        )
    if args.threads is not None:
        threads = args.threads
    elif backend == "jax":
        # Reserve 3 vCPUs for main Python dispatch, JAX PJRT DMA, and BatchPrefetcher.
        threads = max(1, host_limits()[0] - 3)
    else:
        threads = host_limits()[0]
    log_status(
        "startup",
        f"resolved backend={backend} device={device_name} preset={preset_name} "
        f"engine={engine} threads={threads}",
    )

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    actors = evaluator = learner = utilization = None
    try:
        if args.cpu_only_benchmark:
            from evaluator import MockEvaluator, wire_stats
            from hardware import cpu_benchmark_layout
            from learner import BenchmarkLearner

            cfg = recipe(args, None, preset_name=preset_name)
            rng = np.random.default_rng(cfg["seed"])
            n, games, cap = cpu_benchmark_layout(args, cfg, engine=engine)
            evaluator = MockEvaluator(cap)
            learner = BenchmarkLearner(cfg)
            tune_enabled = True
            print(
                f"start mode=cpu-only-benchmark engine={engine} recipe={json.dumps(cfg, sort_keys=True)}",
                flush=True,
            )
        elif backend == "jax":
            from checkpoints import Store

            remote = make_remote(args)
            store = Store(args.workdir, remote)
            state = store.load(validate=lambda s: recipe(args, s, preset_name=preset_name))
            cfg = recipe(args, state, preset_name=preset_name)
            run_jax_tpu_loop(args, cfg, state, store, started, stop, engine, threads)
            return
        else:
            from checkpoints import Store
            from evaluator import LocalTorchEvaluator
            from hardware import Utilization, configure_device, layout
            from learner import LocalTorchLearner

            with status_phase(
                "hardware", f"importing PyTorch and configuring {device_name} device"
            ) as ph:
                import torch

                torch.set_num_threads(2 if device_name == "cpu" else 1)
                device, dtype = configure_device(device_name, args.dtype)
                ph.done_detail = f"device={device}, dtype={dtype}"
            remote = make_remote(args)
            store = Store(args.workdir, remote)
            utilization = Utilization(device)
            state = store.load(validate=lambda s: recipe(args, s, preset_name=preset_name))
            cfg = recipe(args, state, preset_name=preset_name)
            learner = LocalTorchLearner(
                args, cfg, state, store, device, dtype, lambda *a: layout(*a, engine=engine)
            )
            del state
            n, games, cap = learner.actors, learner.games_per_actor, learner.inference_cap
            rng = learner.rng
            evaluator = LocalTorchEvaluator(learner.eval_net, device, dtype, cap)
            tune_enabled = device.type == "cuda"
            print(
                f"start backend=torch arch={learner.arch} step={learner.step} games={learner.completed} "
                f"replay={learner.replay_len} parameters={sum(p.numel() for p in learner.net.parameters())} "
                f"engine={engine} recipe={json.dumps(cfg, sort_keys=True)}",
                flush=True,
            )

        deadline = started + args.seconds if args.seconds else float("inf")
        n, games = tune_search(
            args,
            cfg,
            evaluator,
            n,
            games,
            cap,
            stop,
            deadline,
            enabled=tune_enabled,
            engine=engine,
            threads=threads,
        )
        v2 = cfg.get("arch", "v1") == "v2"
        actors = make_actors(
            engine,
            n,
            games,
            cfg,
            rng.integers(2**63, size=n, dtype=np.int64),
            threads,
            nhwc_mode=False,
            v2=v2,
        )

        loop_label = "CPU benchmark" if args.cpu_only_benchmark else "PyTorch training"
        log_status(
            "startup",
            f"ready; entering {loop_label} loop "
            f"(total startup: {format_duration(time.monotonic() - started)})",
        )
        bench_start = last_log = time.monotonic()
        searched = leaves = batches = updates = 0
        total_searched = total_leaves = total_batches = 0
        infer_s = learn_s = idle_s = 0.0
        total_infer_s = total_idle_s = 0.0
        last_rows = learner.total_rows
        last_games = learner.completed
        last_legal = 0
        loss = None
        rows_per_slot = getattr(actors, "rows_per_slot", games)

        while not stop.is_set():
            now = time.monotonic()
            if (args.seconds and now - started >= args.seconds) or (
                args.max_steps is not None and learner.step >= args.max_steps
            ):
                break
            actors.check()
            learner.poll()
            learner.maybe_save(now, args.checkpoint_minutes)

            t = time.monotonic()
            messages = actors.collect(cap, args.gather_ms, 0 if learner.can_train else 0.05)
            dt = time.monotonic() - t
            idle_s += dt
            total_idle_s += dt

            if messages:
                t = time.monotonic()
                n_batches = evaluator.serve(actors, messages)
                dt = time.monotonic() - t
                infer_s += dt
                total_infer_s += dt
                batches += n_batches
                total_batches += n_batches
                n_leaves = len(messages) * rows_per_slot
                leaves += n_leaves
                total_leaves += n_leaves
                for _, _, simulations, finished in messages:
                    searched += simulations
                    total_searched += simulations
                    learner.ingest(finished)

            if learner.can_train:
                t = time.monotonic()
                loss, advanced, should_publish = learner.train_step()
                if advanced:
                    updates += 1
                if should_publish:
                    evaluator.sync_weights(learner.eval_net)
                learn_s += time.monotonic() - t

            elapsed = time.monotonic() - last_log
            if elapsed >= args.log_seconds:
                if args.cpu_only_benchmark:
                    legal_delta = evaluator.total_legal - last_legal
                    last_legal = evaluator.total_legal
                    stats = {
                        "games": learner.completed,
                        "capped_games": learner.capped,
                        "rows": learner.total_rows,
                        "searches_s": round(searched / elapsed, 1),
                        "leaves_s": round(leaves / elapsed, 1),
                        "mean_infer_batch": round(leaves / max(1, batches), 1),
                        "games_h": round((learner.completed - last_games) * 3600 / elapsed, 1),
                        "new_rows_s": round((learner.total_rows - last_rows) / elapsed, 1),
                        "infer_wall_pct": round(100 * infer_s / elapsed, 1),
                        "actor_wait_pct": round(100 * idle_s / elapsed, 1),
                        **wire_stats(leaves, legal_delta, elapsed),
                    }
                else:
                    stats = {
                        "step": learner.step,
                        "games": learner.completed,
                        "capped_games": learner.capped,
                        "replay": learner.replay_len,
                        "credit": learner.credit,
                        "searches_s": round(searched / elapsed, 1),
                        "leaves_s": round(leaves / elapsed, 1),
                        "mean_infer_batch": round(leaves / max(1, batches), 1),
                        "games_h": round((learner.completed - last_games) * 3600 / elapsed, 1),
                        "new_rows_s": round((learner.total_rows - last_rows) / elapsed, 1),
                        "train_rows_s": round(updates * cfg["batch"] / elapsed, 1),
                        "infer_wall_pct": round(100 * infer_s / elapsed, 1),
                        "train_wall_pct": round(100 * learn_s / elapsed, 1),
                        "gpu_busy_pct": utilization.mean(),
                        "actor_wait_pct": round(100 * idle_s / elapsed, 1),
                        "loss": loss,
                    }
                print(json.dumps(stats), flush=True)
                searched = leaves = batches = updates = 0
                infer_s = learn_s = idle_s = 0.0
                last_rows, last_games, last_log = (
                    learner.total_rows,
                    learner.completed,
                    time.monotonic(),
                )

        actors.close()
        actors = None
        if args.cpu_only_benchmark:
            total_elapsed = max(1e-9, time.monotonic() - bench_start)
            summary = {
                "elapsed_s": round(total_elapsed, 2),
                "actors": n,
                "games_per_actor": games,
                "visits": cfg["visits"],
                "games": learner.completed,
                "capped_games": learner.capped,
                "rows": learner.total_rows,
                "searches_s": round(total_searched / total_elapsed, 1),
                "leaves_s": round(total_leaves / total_elapsed, 1),
                "mean_infer_batch": round(total_leaves / max(1, total_batches), 1),
                "games_h": round(learner.completed * 3600 / total_elapsed, 1),
                "new_rows_s": round(learner.total_rows / total_elapsed, 1),
                "infer_wall_pct": round(100 * total_infer_s / total_elapsed, 1),
                "actor_wait_pct": round(100 * total_idle_s / total_elapsed, 1),
                **wire_stats(total_leaves, evaluator.total_legal, total_elapsed),
            }
            print(f"benchmark_summary {json.dumps(summary)}", flush=True)
        else:
            learner.poll(wait=True)
            learner.save()
            learner.poll(wait=True)
            print(
                f"finished at step={learner.step} games={learner.completed} rows={learner.total_rows}",
                flush=True,
            )
    finally:
        if actors is not None:
            actors.close()
        if evaluator is not None:
            evaluator.close()
        if utilization is not None:
            utilization.close()
        if learner is not None:
            learner.close()


if __name__ == "__main__":
    main()
