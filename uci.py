#!/usr/bin/env python3
"""UCI front end for lc0-from-scratch with Fortran MCTS and fused Winograd V2 CPU inference."""

import argparse
import json
import math
import os
import select
import sys
import time
from collections import Counter, deque
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

MAX_THREADS = 128
DEFAULT_BATCH_SIZE = 8
MAX_BATCH_SIZE = 512

# Startpos packed state (332 bytes) and legal move ids (20 moves) for zero-import warmup.
_WARMUP_STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def _q_to_cp(q):
    qc = max(-0.9999, min(0.9999, float(q)))
    cp = int(round(90.0 * math.tan(1.5637541897 * qc)))
    return max(-30000, min(30000, cp))


def _parse_position_tokens(tokens):
    if tokens[:1] == ["startpos"]:
        fen, tail = "", tokens[1:]
    elif tokens[:1] == ["fen"] and len(tokens) >= 7:
        fen, tail = " ".join(tokens[1:7]), tokens[7:]
    else:
        raise ValueError("expected startpos or fen followed by six FEN fields")
    if tail and tail[0] != "moves":
        raise ValueError("expected moves")
    moves = tail[1:] if tail else []
    return fen, moves


def position(tokens):
    import chess

    fen, moves = _parse_position_tokens(tokens)
    if not fen:
        board = chess.Board()
    else:
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError("invalid FEN position")
    for uci in moves:
        move = board.parse_uci(uci)
        if not move:
            raise ValueError("null move in position history")
        board.push(move)
    return board


def limits(tokens, turn):
    values = {}
    words = iter(tokens)
    for word in words:
        if word == "infinite":
            values[word] = True
        elif word in ("wtime", "btime", "movetime", "winc", "binc", "movestogo", "nodes", "depth"):
            n = int(next(words, ""))
            if n < (1 if word in ("movestogo", "nodes", "depth") else 0):
                raise ValueError(f"invalid {word}")
            values[word] = n
        else:
            raise ValueError(f"unsupported go parameter {word}")
    if "infinite" in values:
        return None, None, None
    side = "w" if turn else "b"
    if "movetime" in values:
        ms = values["movetime"]
    elif side + "time" in values:
        clock = values[side + "time"]
        ms = min(clock, clock / values.get("movestogo", 30) + 0.8 * values.get(side + "inc", 0))
    else:
        return None, values.get("nodes"), values.get("depth")
    reserve = min(15.0, max(3.0, 0.03 * ms))
    return max(0.0, ms - reserve) / 1000.0, values.get("nodes"), values.get("depth")


def load_predictor(args):
    import numpy as np
    import torch
    from inference import Predictor, fortran_uci_available

    threads = getattr(args, "threads", None) or getattr(args, "x_threads", None) or 1
    interop = getattr(args, "x_threads", None) or 1
    torch.set_num_interop_threads(1 if interop else 1)
    predictor = Predictor.from_checkpoint(
        args.checkpoint,
        device_name=args.device,
        threads=threads,
        use_fortran_v2=True,
    )

    # Warm the network at bs=1 (and measure latency) before announcing UCI readiness.
    if fortran_uci_available() and predictor.v2_engine is not None:
        from encoding import MAX_LEGAL, STATE_BYTES
        from inference import FortranUCISearch

        warm = FortranUCISearch(max_batch=1)
        try:
            warm.set_position("", [])
            t0 = time.monotonic()
            warm.step_batch(predictor, 1, 1)
            predictor.warmup_bs1_s = max(1e-4, time.monotonic() - t0)
        finally:
            warm.close()
    else:
        import chess
        from encoding import encode, move_ids

        board = chess.Board()
        req = (encode(board, 1), move_ids(board, list(board.legal_moves)))
        t0 = time.monotonic()
        predictor([req])
        predictor.warmup_bs1_s = max(1e-4, time.monotonic() - t0)

    # Also warm bs=8 for Winograd V2 so MKL buffer/plan initialization doesn't stall move 1.
    if predictor.v2_engine is not None:
        from encoding import MAX_LEGAL, STATE_BYTES

        bs = min(DEFAULT_BATCH_SIZE, getattr(args, "x_batch", None) or DEFAULT_BATCH_SIZE)
        if bs > 1:
            dummy_s = np.zeros((bs, STATE_BYTES), dtype=np.uint8)
            dummy_ids = np.zeros((bs, MAX_LEGAL), dtype=np.uint16)
            dummy_nm = np.full(bs, 20, dtype=np.int32)
            dummy_p = np.empty((bs, MAX_LEGAL), dtype=np.float32)
            dummy_v = np.empty(bs, dtype=np.float32)
            t0 = time.monotonic()
            predictor.v2_engine.eval_packed_legal(dummy_s, dummy_ids, dummy_nm, bs, dummy_p, dummy_v)
            predictor.warmup_bs_s = max(1e-4, time.monotonic() - t0)
            predictor.warmup_bs = bs
        else:
            predictor.warmup_bs_s = predictor.warmup_bs1_s
            predictor.warmup_bs = 1

    predictor.forward_seconds = 0.0
    predictor.seconds = 0.0
    predictor.batches = 0
    predictor.positions = 0
    return predictor


def simulations(
    board,
    predict,
    batch_size=DEFAULT_BATCH_SIZE,
    node_limit=None,
    deadline=None,
    depth_limit=None,
    root_state=None,
):
    from inference import visit, visit_batch
    from search import Node, key

    # Rebuild counts from the actual game history, including a custom FEN root.
    scratch = board.root()
    counts = Counter({key(scratch): 1})
    for move in board.move_stack:
        scratch.push(move)
        counts[key(scratch)] += 1
    root = Node()
    if root_state is not None:
        root_state["root"] = root
        root_state["mate_idx"] = None
    start = time.monotonic()
    step = visit(scratch, counts, root)
    request = next(step, None)
    if request is None:
        return
    try:
        step.send(predict([request])[0])
    except StopIteration:
        pass
    seconds_per_visit = time.monotonic() - start
    unvisited = deque(sorted(range(len(root.moves)), key=root.prior.__getitem__, reverse=True))
    yield root.moves[unvisited[0]], 0

    while node_limit is None or root.total < node_limit:
        size = batch_size if node_limit is None else min(batch_size, node_limit - root.total)
        start = time.monotonic()
        if deadline is not None:
            remaining = deadline - start
            if remaining <= 0:
                return
            size = min(size, max(1, int(remaining / max(seconds_per_visit, 1e-6))))
        before = root.total
        mate, deepest, expanded = visit_batch(scratch, counts, root, predict, unvisited, size)
        if mate is not None:
            if root_state is not None:
                root_state["mate_idx"] = mate
            yield root.moves[mate], root.total
            return
        dt = time.monotonic() - start
        delta = max(1, root.total - before)
        seconds_per_visit = dt / delta
        best = max(range(len(root.moves)), key=lambda i: (root.n[i], root.w[i], root.prior[i]))
        yield root.moves[best], root.total
        if depth_limit is not None and (deepest >= depth_limit or (not unvisited and not expanded)):
            return


def _py_root_stats(py_board, py_root_state):
    root = py_root_state.get("root") if py_root_state else None
    mate_idx = py_root_state.get("mate_idx") if py_root_state else None
    if root is not None and root.moves is not None and len(root.moves) > 0:
        rtot = int(root.total)
        n = len(root.moves)
        entries = []
        for i, mv in enumerate(root.moves):
            vis = int(root.n[i])
            prior = float(root.prior[i])
            raw_q = float(root.w[i] / vis) if vis > 0 else -2.0
            if mate_idx is not None:
                p = 1.0 if i == mate_idx else 0.0
                q_val = 1.0 if i == mate_idx else (round(raw_q, 5) if vis > 0 else None)
            else:
                if rtot > 0:
                    p = vis / rtot
                elif n == 1:
                    p = 1.0
                else:
                    p = prior
                q_val = round(raw_q, 5) if vis > 0 else None
            sort_key = (
                0 if i == mate_idx else 1,
                -vis,
                -(raw_q if vis > 0 else -2.0),
                -prior,
            )
            entries.append((
                sort_key,
                {
                    "uci": mv.uci(),
                    "n": vis,
                    "p": round(p, 6),
                    "prior": round(prior, 6),
                    "q": q_val,
                },
            ))
        entries.sort(key=lambda item: item[0])
        return {
            "total": rtot,
            "mate": mate_idx is not None,
            "moves": [item[1] for item in entries],
        }
    legal = list(py_board.legal_moves)
    n = len(legal)
    p = round(1.0 / n, 6) if n > 0 else 0.0
    return {
        "total": 0,
        "mate": False,
        "moves": [
            {"uci": mv.uci(), "n": 0, "p": p, "prior": p, "q": None}
            for mv in legal
        ],
    }


def _run_fortran_go_step(state):
    """Advance Fortran UCI search by one deadline-aware batch; returns True when search finishes."""
    uci_engine = state["uci_engine"]
    predict = state["predict"]
    batch_size = state["batch_size"]
    node_limit = state["node_limit"]
    deadline = state["deadline"]
    depth_limit = state["depth_limit"]
    nodes = state["nodes"]

    if node_limit is not None and nodes >= node_limit:
        return True

    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return True
    else:
        remaining = None

    if state["root_total"] == 0:
        size = 1
    else:
        size = batch_size
        if node_limit is not None:
            size = min(size, node_limit - nodes)
        if remaining is not None:
            t_fixed = state["t_fixed"]
            t_per_leaf = state["t_per_leaf"]
            # Estimate largest batch that finishes within remaining budget.
            affordable = int((remaining - t_fixed) / max(t_per_leaf, 1e-6))
            if state["steps"] > 0 and (t_fixed + t_per_leaf) > remaining * 1.05:
                return True
            size = min(size, max(1, affordable))

    rem_nodes = -1 if node_limit is None else max(0, node_limit - nodes)
    t0 = time.monotonic()
    added, nn_evals, deepest, mate, done = uci_engine.step_batch(predict, size, rem_nodes)
    dt = time.monotonic() - t0

    state["nodes"] += added
    state["root_total"] += added
    state["steps"] += 1
    if deepest > state["deepest"]:
        state["deepest"] = deepest

    if nn_evals > 0:
        if nn_evals == 1:
            obs1 = dt
            if state["obs_bs1"] is None:
                state["obs_bs1"] = obs1
            else:
                state["obs_bs1"] = 0.7 * state["obs_bs1"] + 0.3 * obs1
            if state["obs_bsN"] is None:
                state["t_per_leaf"] = state["obs_bs1"]
        else:
            state["obs_bsN"] = (nn_evals, dt)
            if state["obs_bs1"] is not None:
                b1 = 1.0
                t1 = state["obs_bs1"]
                bn, tn = state["obs_bsN"]
                if bn > b1 and tn > t1:
                    slope = (tn - t1) / (bn - b1)
                    intercept = max(0.0, t1 - slope)
                    state["t_fixed"] = intercept
                    state["t_per_leaf"] = max(1e-5, slope)
                else:
                    state["t_per_leaf"] = max(1e-5, tn / bn)
            else:
                state["t_per_leaf"] = max(1e-5, dt / nn_evals)

    if mate:
        state["mate"] = True
        return True
    if done:
        return True
    if node_limit is not None and state["nodes"] >= node_limit:
        return True
    if depth_limit is not None and state["deepest"] >= depth_limit:
        return True
    return False


def protocol(config):
    from inference import FortranUCISearch, Predictor, fortran_uci_available

    use_fortran = (
        config.engine == "fortran"
        or (config.engine == "auto" and fortran_uci_available())
    )
    if config.engine == "fortran" and not fortran_uci_available():
        raise RuntimeError("Fortran UCI engine unavailable; run ./build.sh first")

    uci_engine = FortranUCISearch(MAX_BATCH_SIZE) if use_fortran else None
    py_board = None
    if not use_fortran:
        import chess

        py_board = chess.Board()

    predict = None
    py_search = None
    py_root_state = None
    f_state = None
    active = False
    batch_size = config.x_batch or DEFAULT_BATCH_SIZE
    started = None
    deadline = node_limit = depth_limit = None
    best, nodes = "0000", 0
    fd = sys.stdin.fileno()
    pending = bytearray()

    def initialize():
        nonlocal predict
        if predict is None:
            predict = load_predictor(config)

    def finish():
        nonlocal active, py_search, py_root_state, f_state, best, nodes
        if active:
            elapsed = max(time.monotonic() - started, 1e-9)
            forward = predict.forward_seconds if predict is not None else 0.0
            if use_fortran:
                stats = uci_engine.root_stats()
            else:
                stats = _py_root_stats(py_board, py_root_state)
            moves_json = json.dumps(stats, separators=(",", ":"))
            if use_fortran and f_state is not None:
                best_uci, _rtot, _bn, best_q, pv = uci_engine.best_move()
                best = best_uci
                nodes = f_state["nodes"]
                depth = f_state["deepest"]
                score_str = "mate 1" if f_state["mate"] else f"cp {_q_to_cp(best_q)}"
                pv_part = f" pv {pv}" if pv else ""
                print(
                    f"info depth {depth} nodes {nodes} score {score_str} "
                    f"time {int(1000 * elapsed)} nps {int(nodes / elapsed)}{pv_part}\n"
                    f"info string network forward {1000 * forward:.1f} ms "
                    f"({100 * forward / elapsed:.1f}% of go time)\n"
                    f"info string moves {moves_json}\n"
                    f"bestmove {best}",
                    flush=True,
                )
            else:
                print(
                    f"info nodes {nodes} time {int(1000 * elapsed)} nps {int(nodes / elapsed)}\n"
                    f"info string network forward {1000 * forward:.1f} ms "
                    f"({100 * forward / elapsed:.1f}% of go time)\n"
                    f"info string moves {moves_json}\n"
                    f"bestmove {best}",
                    flush=True,
                )
        active = False
        py_search = None
        py_root_state = None
        f_state = None

    try:
        while True:
            if active and deadline is not None and time.monotonic() >= deadline:
                finish()
            end = pending.find(b"\n")
            if end < 0:
                searching = (f_state is not None) or (py_search is not None)
                timeout = 0 if searching else None
                if select.select([fd], [], [], timeout)[0]:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        if pending:
                            pending.extend(b"\n")
                            continue
                        return 0
                    pending.extend(chunk)
                    continue
                if f_state is not None:
                    finished = _run_fortran_go_step(f_state)
                    if finished:
                        if deadline is not None or node_limit is not None or depth_limit is not None:
                            finish()
                        else:
                            # infinite mode: keep bestmove updated but wait for stop
                            best_uci, _, _, _, _ = uci_engine.best_move()
                            best = best_uci
                            nodes = f_state["nodes"]
                            f_state = None
                elif py_search is not None:
                    update = next(py_search, None)
                    if update is None:
                        py_search = None
                        if deadline is not None or node_limit is not None or depth_limit is not None:
                            finish()
                    else:
                        move, nodes = update
                        best = move.uci()
                        if node_limit is not None and nodes >= node_limit:
                            finish()
                continue

            words = pending[:end].decode(errors="replace").split()
            del pending[: end + 1]
            if not words:
                continue
            cmd, args = words[0].lower(), words[1:]
            try:
                if cmd == "quit":
                    return 0
                if cmd == "uci":
                    print("id name lc0-from-scratch", flush=True)
                    print(f"option name Threads type spin default {config.threads} min 1 max {MAX_THREADS}")
                    print(
                        f"option name BatchSize type spin default {config.x_batch or DEFAULT_BATCH_SIZE} "
                        f"min 1 max {MAX_BATCH_SIZE}\nuciok",
                        flush=True,
                    )
                elif cmd == "setoption":
                    if len(args) != 4 or args[0].lower() != "name" or args[2].lower() != "value":
                        raise ValueError("expected name Threads or BatchSize followed by value N")
                    option = args[1].lower()
                    if option not in ("threads", "batchsize"):
                        raise ValueError(f"unknown option {args[1]}")
                    n = int(args[3])
                    maximum = MAX_THREADS if option == "threads" else MAX_BATCH_SIZE
                    if not 1 <= n <= maximum:
                        raise ValueError(f"{args[1]} must be 1..{maximum}")
                    if (
                        (option == "threads" and config.x_threads is not None)
                        or (option == "batchsize" and config.x_batch is not None)
                    ):
                        continue
                    if active:
                        raise ValueError(f"stop search before changing {args[1]}")
                    if option == "batchsize":
                        batch_size = n
                    else:
                        if predict is not None and n != config.threads:
                            predict.set_num_threads(n)
                        config.threads = n
                elif cmd == "isready":
                    initialize()
                    print("readyok", flush=True)
                elif cmd == "stop":
                    finish()
                elif cmd == "ucinewgame":
                    finish()
                    if use_fortran:
                        uci_engine.new_game()
                    else:
                        import chess

                        py_board = chess.Board()
                elif cmd == "position":
                    if use_fortran:
                        fen_str, mv_list = _parse_position_tokens(args)
                        finish()
                        uci_engine.set_position(fen_str, mv_list)
                    else:
                        new_board = position(args)
                        finish()
                        py_board = new_board
                elif cmd == "go":
                    received = time.monotonic()
                    if use_fortran:
                        is_white, n_legal, first_uci, root_total = uci_engine.position_info()
                    else:
                        is_white = py_board.turn
                        py_moves = list(py_board.legal_moves)
                        n_legal = len(py_moves)
                        first_uci = py_moves[0].uci() if py_moves else "0000"
                        root_total = 0

                    seconds, node_limit, depth_limit = limits(args, is_white)
                    if config.x_visits is not None:
                        seconds, node_limit = None, config.x_visits
                    finish()
                    started = received
                    best, nodes = first_uci, 0
                    active = True
                    deadline = None if seconds is None else started + seconds

                    if n_legal == 0 or (n_legal == 1 and config.x_visits is None) or seconds == 0:
                        if deadline is not None or node_limit is not None or depth_limit is not None:
                            finish()
                    else:
                        initialize()
                        assert isinstance(predict, Predictor)
                        predict.forward_seconds = 0.0
                        if use_fortran:
                            w1 = getattr(predict, "warmup_bs1_s", 0.005)
                            w_bs = getattr(predict, "warmup_bs", 1)
                            w_n = getattr(predict, "warmup_bs_s", w1)
                            if w_bs > 1 and w_n > w1:
                                slope = (w_n - w1) / (w_bs - 1)
                                t_fixed = max(0.0, w1 - slope)
                                t_per_leaf = max(1e-5, slope)
                            else:
                                t_fixed = 0.0
                                t_per_leaf = max(1e-5, w1)
                            f_state = {
                                "uci_engine": uci_engine,
                                "predict": predict,
                                "batch_size": batch_size,
                                "node_limit": node_limit,
                                "deadline": deadline,
                                "depth_limit": depth_limit,
                                "nodes": 0,
                                "root_total": root_total,
                                "deepest": 0,
                                "steps": 0,
                                "mate": False,
                                "t_fixed": t_fixed,
                                "t_per_leaf": t_per_leaf,
                                "obs_bs1": w1,
                                "obs_bsN": (w_bs, w_n) if w_bs > 1 else None,
                            }
                        else:
                            py_root_state = {}
                            py_search = simulations(
                                py_board,
                                predict,
                                batch_size,
                                node_limit,
                                deadline,
                                depth_limit,
                                root_state=py_root_state,
                            )
            except ValueError as exc:
                print(f"info string invalid {cmd}: {exc}", flush=True)
    finally:
        if uci_engine is not None:
            uci_engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().with_name("student.pt"),
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--engine",
        choices=("auto", "fortran", "python"),
        default="auto",
        help="Search engine backend (default: auto -> Fortran if built)",
    )
    parser.add_argument(
        "--x-threads",
        type=int,
        help="Fix PyTorch/Fortran thread count and override UCI Threads (1..128)",
    )
    parser.add_argument(
        "--x-batch",
        type=int,
        help="Fix the search batch size and override UCI BatchSize (1..512)",
    )
    parser.add_argument(
        "--x-visits",
        type=int,
        help="Go nodes limit per position. Overrides UCI visits or movetime limits.",
    )
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("supply an existing checkpoint")
    if args.x_threads is not None and not 1 <= args.x_threads <= MAX_THREADS:
        parser.error(f"--x-threads must be 1..{MAX_THREADS}")
    if args.x_batch is not None and not 1 <= args.x_batch <= MAX_BATCH_SIZE:
        parser.error(f"--x-batch must be 1..{MAX_BATCH_SIZE}")
    if args.x_visits is not None and args.x_visits < 1:
        parser.error("--x-visits must be positive")
    args.threads = args.x_threads or min(8, os.cpu_count() or 1)
    # Set native-pool defaults before NumPy and PyTorch are imported.
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    return protocol(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
