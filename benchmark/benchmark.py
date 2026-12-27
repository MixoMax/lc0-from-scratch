#!/usr/bin/env python3
"""Lichess puzzle benchmark talking directly to uci.py over stdin/stdout."""

import argparse
from collections import Counter
from itertools import cycle
import json
from multiprocessing.pool import ThreadPool
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time

from chess import Board, Move
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_UCI_SCRIPT = SCRIPT_DIR.parent / "uci.py"
DEFAULT_BENCHMARK_FILE = SCRIPT_DIR / "student_benchmark_1000_2000_3000_each_20.csv"
RATING_BANDS = [
    ("<=1000", lambda r: r <= 1000),
    ("1001-2000", lambda r: 1000 < r <= 2000),
    ("2001-3000", lambda r: 2000 < r <= 3000),
    (">3000", lambda r: r > 3000),
]


class UCIEngine:
    """Minimal direct stdin/stdout UCI client that captures info string moves JSON."""

    def __init__(self, command, load_timeout=200.0):
        self.command = command
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
        )
        self._stdout_fd = self.proc.stdout.fileno()
        self._pending = bytearray()
        try:
            self._send("uci")
            self._read_until(lambda line: line == "uciok", timeout=load_timeout)
            self._send("isready")
            self._read_until(lambda line: line == "readyok", timeout=load_timeout)
        except Exception:
            self.quit()
            raise

    def _send(self, line):
        if self.proc.poll() is not None:
            raise RuntimeError(f"Engine exited prematurely with code {self.proc.returncode}")
        assert self.proc.stdin is not None
        self.proc.stdin.write((line + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def _read_until(self, predicate, timeout):
        assert self.proc.stdout is not None
        deadline = time.monotonic() + timeout
        collected = []
        while True:
            nl = self._pending.find(b"\n")
            if nl >= 0:
                raw = bytes(self._pending[:nl])
                del self._pending[: nl + 1]
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    collected.append(line)
                    if predicate(line):
                        return collected
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for engine response after {timeout:.1f}s")
            ready, _, _ = select.select([self._stdout_fd], [], [], remaining)
            if not ready:
                raise TimeoutError(f"Timed out waiting for engine response after {timeout:.1f}s")
            chunk = os.read(self._stdout_fd, 65536)
            if not chunk:
                if self._pending:
                    self._pending.extend(b"\n")
                    continue
                raise RuntimeError(f"Engine EOF before expected response (code={self.proc.poll()})")
            self._pending.extend(chunk)

    def new_game(self):
        self._send("ucinewgame")

    def go(self, initial_fen, moves_uci, movetime_ms, timeout_pad=30.0):
        if moves_uci:
            self._send(f"position fen {initial_fen} moves {' '.join(moves_uci)}")
        else:
            self._send(f"position fen {initial_fen}")
        self._send(f"go movetime {movetime_ms}")

        timeout = max(timeout_pad, movetime_ms / 1000.0 + timeout_pad)
        lines = self._read_until(lambda line: line.startswith("bestmove "), timeout=timeout)

        bestmove = "0000"
        depth = 0
        nodes = 0
        nps = 0
        moves_stats = {"total": 0, "mate": False, "moves": []}

        for line in lines:
            if line.startswith("info string moves "):
                payload = line[len("info string moves ") :]
                moves_stats = json.loads(payload)
            elif line.startswith("info ") and not line.startswith("info string "):
                tokens = line.split()
                i = 1
                while i < len(tokens):
                    tok = tokens[i]
                    if tok == "depth" and i + 1 < len(tokens):
                        try:
                            depth = int(tokens[i + 1])
                        except ValueError:
                            pass
                        i += 2
                    elif tok == "nodes" and i + 1 < len(tokens):
                        try:
                            nodes = int(tokens[i + 1])
                        except ValueError:
                            pass
                        i += 2
                    elif tok == "nps" and i + 1 < len(tokens):
                        try:
                            nps = int(tokens[i + 1])
                        except ValueError:
                            pass
                        i += 2
                    elif tok == "pv":
                        break
                    else:
                        i += 1
            elif line.startswith("bestmove "):
                parts = line.split()
                if len(parts) >= 2:
                    bestmove = parts[1]

        return {
            "bestmove": bestmove,
            "depth": depth,
            "nodes": nodes,
            "nps": nps,
            "total": int(moves_stats.get("total", 0)),
            "mate": bool(moves_stats.get("mate", False)),
            "moves": moves_stats.get("moves", []),
        }

    def quit(self):
        if self.proc.poll() is not None:
            return
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.write(b"quit\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3.0)


def percentile(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(len(s) * q))
    return s[idx]


def fmt_pct(x):
    return f"{100.0 * x:.2f}%"


def fmt_move_entry(m, expected_uci):
    mark = "*" if m["uci"] == expected_uci else " "
    q_str = f"{m['q']:+.3f}" if m.get("q") is not None else "n/a"
    return (
        f"{mark}{m['uci']} p={100.0 * m['p']:.1f}% "
        f"(n={m['n']}, prior={100.0 * m['prior']:.1f}%, q={q_str})"
    )


def print_puzzle_detail(puzzle, top_k):
    print(
        f"{puzzle['PuzzleId']}({puzzle['Rating']:.0f}) - {puzzle['Moves']} - "
        f"{puzzle['PlayedMoves']} - {puzzle['Themes']} - "
        f"https://lichess.org/training/{puzzle['PuzzleId']}"
    )
    for mv in puzzle["MoveLogs"]:
        status = "OK" if mv["correct"] else "MISS"
        if mv["alt_mate"]:
            status = "ALT_MATE"
        elif mv["in_top_k"] and not mv["correct"]:
            status = f"MISS(top{top_k})"
        q_str = f"{mv['q']:+.3f}" if mv.get("q") is not None else "n/a"
        top_str = ", ".join(fmt_move_entry(entry, mv["expected"]) for entry in mv["top_moves"])
        gap_str = f", gap={100.0 * mv['prob_gap_to_top1']:.1f}%" if not mv["correct"] else ""
        print(
            f"  [ply {mv['engine_move_idx']}] exp={mv['expected']} played={mv['played']} [{status}] | "
            f"exp: rank={mv['rank']} p={100.0 * mv['prob']:.1f}% "
            f"(n={mv['visits']}/{mv['root_total']}, prior={100.0 * mv['prior']:.1f}%, q={q_str}{gap_str})"
        )
        print(f"          top{top_k}: {top_str}")


def build_engine_command(args):
    uci_script = DEFAULT_UCI_SCRIPT
    checkpoint = str(Path(args.checkpoint).resolve())
    cmd = [
        sys.executable,
        str(uci_script),
        checkpoint,
        "--engine",
        args.engine,
        "--x-threads",
        str(args.threads),
    ]
    if args.visits is not None:
        cmd.extend(["--x-visits", str(args.visits)])
    if args.batch is not None:
        cmd.extend(["--x-batch", str(args.batch)])
    return cmd


def summarize_moves(move_logs, n_puzzles, expected_solve_sum, top_k):
    m = len(move_logs)
    if m == 0:
        return {}
    top1_hits = sum(1 for x in move_logs if x["correct"])
    topk_hits = sum(1 for x in move_logs if x["in_top_k"])
    mrr = sum(1.0 / x["effective_rank"] for x in move_logs) / m
    avg_prob = sum(x["effective_prob"] for x in move_logs) / m
    sum_deficit = sum(x["prob_deficit"] for x in move_logs)
    avg_gap = sum(x["prob_gap_to_top1"] for x in move_logs) / m
    sum_gap = sum(x["prob_gap_to_top1"] for x in move_logs)
    misses = [x for x in move_logs if not x["correct"]]
    avg_gap_miss = (sum(x["prob_gap_to_top1"] for x in misses) / len(misses)) if misses else 0.0
    avg_prior = sum(x["effective_prior"] for x in move_logs) / m
    sum_prior_deficit = sum(1.0 - x["effective_prior"] for x in move_logs)
    avg_nodes = sum(x["nodes"] for x in move_logs) / m
    avg_nps = sum(x["nps"] for x in move_logs) / m
    avg_depth = sum(x["depth"] for x in move_logs) / m
    return {
        "n_moves": m,
        "top1_hits": top1_hits,
        "top1_acc": top1_hits / m,
        f"top{top_k}_hits": topk_hits,
        f"top{top_k}_acc": topk_hits / m,
        "mrr": mrr,
        "expected_puzzles_solved": expected_solve_sum,
        "expected_puzzle_solve_rate": (expected_solve_sum / n_puzzles) if n_puzzles else 0.0,
        "avg_correct_prob": avg_prob,
        "sum_prob_deficit": sum_deficit,
        "avg_gap_to_top1": avg_gap,
        "sum_gap_to_top1": sum_gap,
        "avg_gap_on_misses": avg_gap_miss,
        "avg_correct_prior": avg_prior,
        "sum_prior_deficit": sum_prior_deficit,
        "avg_nodes": avg_nodes,
        "avg_nps": avg_nps,
        "avg_depth": avg_depth,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Path to model checkpoint (.pt)")
    parser.add_argument(
        "-f",
        "--benchmark-file",
        type=Path,
        default=DEFAULT_BENCHMARK_FILE,
        help="Path to Lichess puzzle CSV",
    )
    parser.add_argument(
        "--movetime",
        type=float,
        default=2.0,
        help="Time per move in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Passed to uci.py as --x-threads (default: 8)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel engine subprocesses (default: 1)",
    )
    parser.add_argument(
        "--visits",
        type=int,
        default=None,
        help="Optional fixed visit budget passed as --x-visits",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="Optional batch size passed as --x-batch",
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "fortran", "python"),
        default="auto",
        help="Search engine backend passed to uci.py (default: auto)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top engine moves to log per position (default: 3)",
    )
    parser.add_argument(
        "--stop-on-fail",
        action="store_true",
        help="Stop evaluating a puzzle after the first incorrect move",
    )
    parser.add_argument(
        "--log-all",
        action="store_true",
        help="Print per-move top-k details for passed puzzles as well as failed ones",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON results for checkpoint comparison",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    engine_cmd = build_engine_command(args)
    movetime_ms = max(0, int(round(args.movetime * 1000.0)))
    top_k = max(1, args.top_k)

    puzzle_df = pd.read_csv(args.benchmark_file)
    puzzles = puzzle_df.to_dict("records")
    for puzzle in puzzles:
        puzzle["Failed"] = False
        puzzle["PlayedMoves"] = ""
        puzzle["AltMate"] = False
        puzzle["MoveLogs"] = []
        puzzle["ExpectedSolveProb"] = 1.0

    n_engine_moves = sum(len(p["Moves"].split(" ")) // 2 for p in puzzles)
    print(f"Running benchmark with {len(puzzles)} puzzles and {n_engine_moves} moves")

    load_times = []
    move_times = []
    lock = threading.Lock()
    thread_local = threading.local()
    engines = []

    def init_worker():
        t_start = time.time()
        engine = UCIEngine(engine_cmd, load_timeout=200.0)
        elapsed = time.time() - t_start
        with lock:
            load_times.append(elapsed)
            engines.append(engine)
        thread_local.engine = engine

    def run_puzzle(puzzle):
        engine = thread_local.engine
        engine.new_game()

        board = Board(puzzle["FEN"])
        moves = puzzle["Moves"].split(" ")
        history_moves = []
        played_display = []
        first_fail_played = None
        move_logs = []
        expected_solve_prob = 1.0
        engine_move_idx = 0

        for player, solution_move in zip(cycle(["PUZZLE", "ENGINE"]), moves):
            if player == "ENGINE":
                engine_move_idx += 1
                t_start = time.time()
                res = engine.go(puzzle["FEN"], history_moves, movetime_ms)
                elapsed = time.time() - t_start
                with lock:
                    move_times.append(elapsed)

                bestmove_uci = res["bestmove"]
                res_moves = res["moves"]
                root_total = res["total"]

                # Look up expected solution move in returned root stats
                sol_entry = None
                sol_rank = len(res_moves) + 1
                for idx, entry in enumerate(res_moves, start=1):
                    if entry["uci"] == solution_move:
                        sol_entry = entry
                        sol_rank = idx
                        break
                sol_prob = float(sol_entry["p"]) if sol_entry is not None else 0.0
                sol_prior = float(sol_entry["prior"]) if sol_entry is not None else 0.0
                sol_visits = int(sol_entry["n"]) if sol_entry is not None else 0
                sol_q = sol_entry["q"] if sol_entry is not None else None

                played_entry = next((e for e in res_moves if e["uci"] == bestmove_uci), None)
                played_prob = float(played_entry["p"]) if played_entry is not None else 0.0
                played_prior = float(played_entry["prior"]) if played_entry is not None else 0.0

                exact_hit = bestmove_uci == solution_move
                alt_mate = False
                if not exact_hit:
                    test_board = board.copy(stack=False)
                    try:
                        engine_mv = Move.from_uci(bestmove_uci)
                        if engine_mv in test_board.legal_moves:
                            test_board.push(engine_mv)
                            if test_board.is_checkmate():
                                alt_mate = True
                    except ValueError:
                        pass

                correct = exact_hit or alt_mate
                if alt_mate:
                    effective_prob = max(sol_prob, played_prob)
                    effective_prior = max(sol_prior, played_prior)
                    effective_rank = 1
                    prob_gap_to_top1 = 0.0
                    prob_deficit = max(0.0, 1.0 - effective_prob)
                else:
                    effective_prob = sol_prob
                    effective_prior = sol_prior
                    effective_rank = sol_rank
                    top1_prob = float(res_moves[0]["p"]) if res_moves else 0.0
                    prob_gap_to_top1 = max(0.0, top1_prob - sol_prob)
                    prob_deficit = max(0.0, 1.0 - sol_prob)

                expected_solve_prob *= effective_prob

                move_logs.append(
                    {
                        "engine_move_idx": engine_move_idx,
                        "expected": solution_move,
                        "played": bestmove_uci,
                        "correct": correct,
                        "alt_mate": alt_mate,
                        "rank": sol_rank,
                        "effective_rank": effective_rank,
                        "in_top_k": effective_rank <= top_k,
                        "prob": sol_prob,
                        "effective_prob": effective_prob,
                        "prior": sol_prior,
                        "effective_prior": effective_prior,
                        "visits": sol_visits,
                        "root_total": root_total,
                        "q": sol_q,
                        "prob_deficit": prob_deficit,
                        "prob_gap_to_top1": prob_gap_to_top1,
                        "top_moves": res_moves[:top_k],
                        "nodes": res["nodes"],
                        "depth": res["depth"],
                        "nps": res["nps"],
                        "elapsed": elapsed,
                    }
                )

                if alt_mate:
                    played_display.append(bestmove_uci)
                    puzzle["AltMate"] = True
                    break

                if not exact_hit:
                    if not puzzle["Failed"]:
                        first_fail_played = " ".join(played_display + [bestmove_uci])
                        puzzle["Failed"] = True
                    if args.stop_on_fail:
                        break
                    # Continue along canonical solution line so all checkpoints see the same positions
                    sol_mv = Move.from_uci(solution_move)
                    board.push(sol_mv)
                    history_moves.append(solution_move)
                    played_display.append(solution_move)
                else:
                    mv = Move.from_uci(bestmove_uci)
                    board.push(mv)
                    history_moves.append(bestmove_uci)
                    played_display.append(bestmove_uci)
            else:
                puzzle_move = Move.from_uci(solution_move)
                board.push(puzzle_move)
                history_moves.append(solution_move)
                played_display.append(solution_move)

        puzzle["PlayedMoves"] = (
            first_fail_played if first_fail_played is not None else " ".join(played_display)
        )
        puzzle["MoveLogs"] = move_logs
        puzzle["ExpectedSolveProb"] = expected_solve_prob
        return 0 if puzzle["Failed"] else 1

    try:
        with ThreadPool(args.workers, initializer=init_worker) as pool:
            results = pool.imap_unordered(run_puzzle, puzzles)
            try:
                from tqdm import tqdm

                score = sum(tqdm(results, total=len(puzzles), desc="Benchmark", unit="puzzle"))
            except ImportError:
                score = sum(results)
    finally:
        for engine in engines:
            engine.quit()

    alt_mates = [p for p in puzzles if p["AltMate"]]
    all_move_logs = [mv for p in puzzles for mv in p["MoveLogs"]]
    expected_solve_sum = sum(p["ExpectedSolveProb"] for p in puzzles)
    summary = summarize_moves(all_move_logs, len(puzzles), expected_solve_sum, top_k)

    print(f"SCORE: {score}/{len(puzzles)} ({len(alt_mates)} solved with an alternative mate)\n")

    if summary:
        m = summary["n_moves"]
        print("Move-Level & Sampling Metrics:")
        print(f"  Move Top-1 Accuracy: {summary['top1_hits']}/{m} ({fmt_pct(summary['top1_acc'])})")
        print(
            f"  Move Top-{top_k} Accuracy: {summary[f'top{top_k}_hits']}/{m} "
            f"({fmt_pct(summary[f'top{top_k}_acc'])})"
        )
        print(f"  Mean Reciprocal Rank (MRR): {summary['mrr']:.4f}")
        print(
            f"  Expected Puzzles Solved (Sampling): {summary['expected_puzzles_solved']:.2f}/"
            f"{len(puzzles)} ({fmt_pct(summary['expected_puzzle_solve_rate'])})"
        )
        print(
            f"  Correct Move Prob (MCTS): avg {fmt_pct(summary['avg_correct_prob'])}, "
            f"sum(1-p)={summary['sum_prob_deficit']:.3f}"
        )
        print(
            f"  Gap to Top-1 (MCTS): avg {fmt_pct(summary['avg_gap_to_top1'])}, "
            f"sum(p1-p*)={summary['sum_gap_to_top1']:.3f}, "
            f"avg on misses={fmt_pct(summary['avg_gap_on_misses'])}"
        )
        print(
            f"  Correct Move Prior (NN): avg {fmt_pct(summary['avg_correct_prior'])}, "
            f"sum(1-prior)={summary['sum_prior_deficit']:.3f}"
        )
        print(
            f"  Search Stats: avg nodes={summary['avg_nodes']:.1f}, "
            f"avg nps={summary['avg_nps']:.1f}, avg depth={summary['avg_depth']:.2f}\n"
        )

    # Rating band breakdown
    band_rows = []
    for label, pred in RATING_BANDS:
        bp = [p for p in puzzles if pred(float(p["Rating"]))]
        if not bp:
            continue
        b_logs = [mv for p in bp for mv in p["MoveLogs"]]
        b_solved = sum(1 for p in bp if not p["Failed"])
        b_sum = summarize_moves(
            b_logs, len(bp), sum(p["ExpectedSolveProb"] for p in bp), top_k
        )
        band_rows.append((label, b_solved, len(bp), b_sum))

    if band_rows:
        print("Breakdown by Rating Band:")
        print(
            f"  {'Band':<10} {'Solved':>8} {'Top-1':>9} {f'Top-{top_k}':>9} "
            f"{'Avg P':>8} {'Sum(1-p)':>9} {'Sum(p1-p*)':>11} {'Avg Prior':>10}"
        )
        for label, b_solved, b_total, bs in band_rows:
            print(
                f"  {label:<10} {f'{b_solved}/{b_total}':>8} "
                f"{fmt_pct(bs['top1_acc']):>9} {fmt_pct(bs[f'top{top_k}_acc']):>9} "
                f"{fmt_pct(bs['avg_correct_prob']):>8} {bs['sum_prob_deficit']:>9.3f} "
                f"{bs['sum_gap_to_top1']:>11.3f} {fmt_pct(bs['avg_correct_prior']):>10}"
            )
        print("")

    for label, times in [("Engine Load Time", load_times), ("Engine Move Time", move_times)]:
        if times:
            print(f"{label}:")
            print(f"  Average: {sum(times) / len(times):.4f} seconds")
            print(f"  Min: {min(times):.4f} seconds")
            print(f"  Max: {max(times):.4f} seconds")
            print(f"  95th Percentile: {percentile(times, 0.95):.4f} seconds")
            print(f"  99th Percentile: {percentile(times, 0.99):.4f} seconds")
            print(f"  Total: {sum(times):.4f} seconds\n")

    if alt_mates:
        print("Alternative mates")
        print("-----------------")
        for puzzle in alt_mates:
            print(
                f"{puzzle['PuzzleId']} - expected {puzzle['Moves']} - "
                f"played {puzzle['PlayedMoves']} | https://lichess.org/training/{puzzle['PuzzleId']}"
            )
        print("")

    failed_puzzles = [p for p in puzzles if p["Failed"]]
    if failed_puzzles:
        failed_categories_str = " ".join(p["Themes"] for p in failed_puzzles).strip()
        counted = Counter(failed_categories_str.split(" "))
        print("Failed Categories:")
        print("------------------")
        for category, count in sorted(counted.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"{category}: {count}")
        print("")

        print("Failed Puzzles")
        print("--------------")
        print("ID (Rating) - Expected Moves - Played Moves - Categories - Link")
        for puzzle in failed_puzzles:
            print_puzzle_detail(puzzle, top_k)
        print("")

    if args.log_all:
        passed_puzzles = [p for p in puzzles if not p["Failed"]]
        if passed_puzzles:
            print("Passed Puzzles")
            print("--------------")
            print("ID (Rating) - Expected Moves - Played Moves - Categories - Link")
            for puzzle in passed_puzzles:
                print_puzzle_detail(puzzle, top_k)
            print("")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "benchmark_file": str(args.benchmark_file),
            "engine_command": engine_cmd,
            "movetime": args.movetime,
            "top_k": top_k,
            "stop_on_fail": args.stop_on_fail,
            "score": score,
            "total_puzzles": len(puzzles),
            "alt_mates": len(alt_mates),
            "summary": summary,
            "rating_bands": {
                label: {"solved": b_solved, "total": b_total, **bs}
                for label, b_solved, b_total, bs in band_rows
            },
            "load_times": load_times,
            "move_times": move_times,
            "puzzles": [
                {
                    "PuzzleId": p["PuzzleId"],
                    "Rating": float(p["Rating"]),
                    "Themes": p["Themes"],
                    "ExpectedMoves": p["Moves"],
                    "PlayedMoves": p["PlayedMoves"],
                    "Failed": p["Failed"],
                    "AltMate": p["AltMate"],
                    "ExpectedSolveProb": p["ExpectedSolveProb"],
                    "MoveLogs": p["MoveLogs"],
                }
                for p in puzzles
            ],
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
