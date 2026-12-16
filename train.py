"""AlphaZero-style chess self-play and training. Run python train.py --help."""

import argparse
import json
import os
import signal
import threading
import time
from pathlib import Path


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
        "--cpu-only-benchmark",
        action="store_true",
        help="benchmark pure CPU self-play with a mock evaluator (skips GPU, replay, and checkpoints)",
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
    p.add_argument("--device", choices=["cuda", "cpu", "tpu"], default="cuda")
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
        "--actors", type=int, help="CPU search processes (default uses CPU quota and RAM)"
    )
    p.add_argument("--games-per-actor", type=int, help="concurrent games in each search process")
    p.add_argument(
        "--inference-batch", type=int, help="cap on evaluator batch (default benchmarks GPU or 512)"
    )
    p.add_argument("--microbatch", type=int, help="training microbatch (default benchmarks GPU)")
    for name, desc in RECIPE.items():
        p.add_argument(
            "--" + name.replace("_", "-"),
            type=type(desc),
            help=f"new-run default {desc}; restored on resume",
        )
    args = p.parse_args()
    if not args.cpu_only_benchmark and not args.local_only and not args.server:
        p.error("set CHECKPOINT_URL or pass --server or --local-only")
    if args.cpu_only_benchmark and args.max_steps is not None:
        p.error("--max-steps cannot be used with --cpu-only-benchmark")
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


RECIPE = {
    "width": 96,
    "blocks": 8,
    "batch": 512,
    "visits": 128,
    "plies": 192,
    "capacity": 1000000,
    "warm_rows": 4096,
    "reuse": 4,
    "seed": 1234,
    "lr": 0.05,
    "decay_steps": 500000,
}


def recipe(args, state):
    cfg = state["config"].copy() if state else RECIPE.copy()
    for k in RECIPE:
        value = getattr(args, k)
        if value is not None:
            if state and cfg[k] != value and k != "visits":
                raise ValueError(
                    f"--{k} changes a saved learning setting ({cfg[k]}); use a separate store for a new run"
                )
            cfg[k] = value
    if any(v <= 0 for k, v in cfg.items() if k != "seed") or cfg["seed"] < 0:
        raise ValueError("recipe values must be positive and seed nonnegative")
    if (
        cfg["warm_rows"] > cfg["capacity"]
        or cfg["batch"] & (cfg["batch"] - 1)
        or cfg["visits"] > 32000
    ):
        raise ValueError(
            "warm-rows must fit replay, batch must be a power of two, visits must be <=32000"
        )
    return cfg


def make_actors(engine, n, games, cfg, seeds, threads):
    from selfplay import Actors, FortranActors

    if engine == "fortran":
        return FortranActors(n, games, cfg, seeds, threads=threads)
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
    best, best_rate = layouts[0], 0.0
    for workers, slots in dict.fromkeys(layouts):
        if stop.is_set() or time.monotonic() >= deadline:
            break
        seeds = np.random.default_rng(cfg["seed"]).integers(2**63, size=workers, dtype=np.int64)
        pool = make_actors(engine, workers, slots, cfg, seeds, threads)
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
                leaves += len(msgs) * slots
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
    print(
        f"selected actors={best[0]} games_per_actor={best[1]} measured_searches_s={best_rate:.1f}",
        flush=True,
    )
    return best


def main():
    started = time.monotonic()
    args = arguments()
    # Spawned actors only import NumPy and chess; each uses one CPU thread.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

    import numpy as np

    from hardware import host_limits
    from selfplay import fortran_available

    engine = ("fortran" if fortran_available() else "python") if args.engine == "auto" else args.engine
    if engine == "fortran" and not fortran_available():
        raise FileNotFoundError(
            "Fortran engine requested but bin/libbb_chess.so was not found; run ./build.sh"
        )
    threads = args.threads or host_limits()[0]

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    actors = evaluator = learner = utilization = None
    try:
        if args.cpu_only_benchmark:
            from evaluator import MockEvaluator, wire_stats
            from hardware import cpu_benchmark_layout
            from learner import BenchmarkLearner

            cfg = recipe(args, None)
            rng = np.random.default_rng(cfg["seed"])
            n, games, cap = cpu_benchmark_layout(args, cfg, engine=engine)
            evaluator = MockEvaluator(cap)
            learner = BenchmarkLearner(cfg)
            tune_enabled = True
            print(
                f"start mode=cpu-only-benchmark engine={engine} recipe={json.dumps(cfg, sort_keys=True)}",
                flush=True,
            )
        else:
            import torch

            from checkpoints import Remote, Store
            from evaluator import LocalTorchEvaluator
            from hardware import Utilization, configure_device, layout
            from learner import LocalTorchLearner

            torch.set_num_threads(2 if args.device == "cpu" else 1)
            device, dtype = configure_device(args.device, args.dtype)
            remote = None if args.local_only else Remote(args.server, os.getenv("CHECKPOINT_TOKEN"))
            store = Store(args.workdir, remote)
            utilization = Utilization(device)
            state = store.load()
            cfg = recipe(args, state)
            learner = LocalTorchLearner(
                args, cfg, state, store, device, dtype, lambda *a: layout(*a, engine=engine)
            )
            del state
            n, games, cap = learner.actors, learner.games_per_actor, learner.inference_cap
            rng = learner.rng
            evaluator = LocalTorchEvaluator(learner.net, device, dtype, cap)
            tune_enabled = device.type == "cuda"
            print(
                f"start step={learner.step} games={learner.completed} replay={learner.replay_len} "
                f"parameters={sum(p.numel() for p in learner.net.parameters())} "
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
        actors = make_actors(
            engine, n, games, cfg, rng.integers(2**63, size=n, dtype=np.int64), threads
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
                n_leaves = len(messages) * games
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
                    evaluator.sync_weights(learner.net)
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
