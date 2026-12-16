#!/usr/bin/env python3
"""Bit-for-bit parity and MCTS sanity tests for bin/libbb_chess.so vs python-chess/encoding.py."""

import ctypes
from collections import Counter
import time

import chess
import numpy as np

from encoding import ACTIONS, INDEX, MAX_LEGAL, N_ACTIONS, STATE_BYTES, encode, move_ids
from evaluator import MockEvaluator
from search import key, terminal_value
from selfplay import FortranActors, load_fortran_lib


def setup_test_bindings(lib):
    lib.f_test_perft.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32]
    lib.f_test_perft.restype = ctypes.c_int64

    lib.f_test_action_id.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.f_test_action_id.restype = ctypes.c_int32

    lib.f_test_play_and_encode.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.f_test_play_and_encode.restype = None


def test_perft(lib):
    # Standard Chess Programming Wiki Perft suite
    cases = [
        ("", 5, 4865609),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624),
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333),
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487),
        ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594),
    ]
    for fen, depth, expected in cases:
        b_fen = fen.encode("ascii")
        t0 = time.perf_counter()
        got = lib.f_test_perft(b_fen, len(b_fen), depth)
        dt = time.perf_counter() - t0
        assert got == expected, f"Perft mismatch for {fen!r} d={depth}: got {got}, want {expected}"
        print(f"  perft d={depth} nodes={got:,} ({got / dt / 1e6:.1f} MN/s) OK")


def test_actions(lib):
    for a, b, p in ACTIONS:
        # Use a king square != a so non-castling king-two-square slides aren't remapped.
        ksq_w = 0 if a != 0 else 1
        ksq_b = ksq_w ^ 56
        got_w = lib.f_test_action_id(0, ksq_w, a, b, p)
        want = INDEX[a, b, p]
        assert got_w == want, f"White action mismatch ({a},{b},{p}): {got_w} != {want}"
        got_b = lib.f_test_action_id(1, ksq_b, a ^ 56, b ^ 56, p)
        assert got_b == want, f"Black action mismatch ({a},{b},{p}): {got_b} != {want}"
    # Castling mapping checks
    assert lib.f_test_action_id(0, 4, 4, 6, 0) == INDEX[4, 7, 0]
    assert lib.f_test_action_id(0, 4, 4, 2, 0) == INDEX[4, 0, 0]
    assert lib.f_test_action_id(1, 60, 60, 62, 0) == INDEX[4, 7, 0]
    assert lib.f_test_action_id(1, 60, 60, 58, 0) == INDEX[4, 0, 0]
    print(f"  action table ({len(ACTIONS)} actions + 4 castlings) OK")


def compare_sequence(lib, fen, moves_uci):
    board = chess.Board(fen) if fen else chess.Board()
    counts = Counter({key(board): 1})
    hist_from = []
    hist_to = []
    hist_promo = []

    def check_current(step_idx):
        b_fen = fen.encode("ascii")
        n_hist = len(hist_from)
        hf = np.array(hist_from, dtype=np.int32)
        ht = np.array(hist_to, dtype=np.int32)
        hp = np.array(hist_promo, dtype=np.int32)
        f_state = np.empty(STATE_BYTES, dtype=np.uint8)
        f_ids = np.empty(MAX_LEGAL, dtype=np.uint16)
        nm = ctypes.c_int32()
        occ = ctypes.c_int32()
        is_term = ctypes.c_int32()
        tval = ctypes.c_float()
        lib.f_test_play_and_encode(
            b_fen,
            len(b_fen),
            n_hist,
            hf.ctypes.data if n_hist else 0,
            ht.ctypes.data if n_hist else 0,
            hp.ctypes.data if n_hist else 0,
            f_state.ctypes.data,
            f_ids.ctypes.data,
            ctypes.byref(nm),
            ctypes.byref(occ),
            ctypes.byref(is_term),
            ctypes.byref(tval),
        )
        assert nm.value >= 0, f"Move replay failed at fen={fen!r} step={step_idx}"

        py_moves = list(board.legal_moves)
        py_occ = counts[key(board)]
        py_term = terminal_value(board, py_occ, py_moves)
        py_state = np.frombuffer(encode(board, py_occ), dtype=np.uint8)
        py_ids = move_ids(board, py_moves)

        assert nm.value == len(py_moves), (
            f"n_moves mismatch at {board.fen()} step={step_idx}: {nm.value} != {len(py_moves)}"
        )
        assert occ.value == py_occ, (
            f"occurrences mismatch at {board.fen()} step={step_idx}: {occ.value} != {py_occ}"
        )
        assert (is_term.value == 1) == (py_term is not None), (
            f"terminal mismatch at {board.fen()}: {is_term.value} vs {py_term}"
        )
        if py_term is not None:
            assert abs(tval.value - py_term) < 1e-6, f"term val {tval.value} != {py_term}"
        assert np.array_equal(f_state, py_state), (
            f"encode() byte mismatch at {board.fen()} step={step_idx}:\n"
            f"  diff indices: {np.where(f_state != py_state)[0]}\n"
            f"  fortran: {f_state[f_state != py_state]}\n"
            f"  python:  {py_state[f_state != py_state]}"
        )
        f_set = set(f_ids[: nm.value].tolist())
        p_set = set(py_ids.tolist())
        assert f_set == p_set, (
            f"move_ids set mismatch at {board.fen()}: {f_set ^ p_set}"
        )
        assert np.all(f_ids[nm.value :] == N_ACTIONS)

    check_current(0)
    for idx, uci in enumerate(moves_uci, start=1):
        mv = chess.Move.from_uci(uci)
        assert mv in board.legal_moves
        board.push(mv)
        counts[key(board)] += 1
        hist_from.append(mv.from_square)
        hist_to.append(mv.to_square)
        hist_promo.append(mv.promotion or 0)
        check_current(idx)


def test_differential_fuzz(lib):
    rng = np.random.default_rng(20261216)

    # Targeted edge-case scenarios
    # 1. Threefold repetition + legal vs pseudo-legal EP + castling + opposite-colored bishops
    compare_sequence(lib, "", ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"])
    # 2. Horizontal EP pin and legal EP repetition distinction
    compare_sequence(lib, "8/8/8/K2p3r/8/8/4P3/7k w - - 0 1", ["e2e4", "h5h4"])
    compare_sequence(lib, "8/3p4/8/K3P2r/8/8/8/7k b - - 0 1", ["d7d5"])
    # 3. 50-move draw boundary + mate on 100th halfmove precedence
    compare_sequence(lib, "7k/5Q2/6K1/8/8/8/8/8 w - - 99 100", ["f7g7"])
    compare_sequence(lib, "7k/5Q2/6K1/8/8/8/8/8 w - - 99 100", ["f7f8"])
    # 4. Insufficient material cases (K+B vs K+B same color vs opposite color, K+N+N vs K, K+N vs K+N)
    for fen in [
        "8/8/4k3/8/8/2B5/4K3/5b2 w - - 0 1",
        "8/8/4k3/8/8/2B5/4K3/4b3 w - - 0 1",
        "8/8/4k3/8/8/2N5/4K3/4n3 w - - 0 1",
        "8/8/4k3/8/8/2NN4/4K3/8 w - - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    ]:
        compare_sequence(lib, fen, [])

    # 5. 150 random games (10,000+ plies)
    total_positions = 0
    starting_fens = [
        "",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ]
    for g in range(150):
        fen = starting_fens[g % len(starting_fens)]
        board = chess.Board(fen) if fen else chess.Board()
        counts = Counter({key(board): 1})
        moves_uci = []
        for _ in range(80):
            legal = list(board.legal_moves)
            if terminal_value(board, counts[key(board)], legal) is not None:
                break
            mv = legal[int(rng.integers(len(legal)))]
            board.push(mv)
            counts[key(board)] += 1
            moves_uci.append(mv.uci())
        compare_sequence(lib, fen, moves_uci)
        total_positions += len(moves_uci) + 1
    print(f"  differential fuzz ({total_positions:,} positions) bit-for-bit parity OK")


def test_fortran_actors_e2e():
    cfg = {"visits": 32, "plies": 64}
    actors = FortranActors(3, 32, cfg, [123456], threads=4)
    ev = MockEvaluator(64)
    finished_games = 0
    total_rows = 0
    try:
        t0 = time.perf_counter()
        while finished_games < 20 and time.perf_counter() - t0 < 15.0:
            actors.check()
            msgs = actors.collect(64, 1.5, 0.05)
            if not msgs:
                continue
            ev.serve(actors, msgs)
            for _, widest, searched, finished in msgs:
                assert 1 <= widest <= MAX_LEGAL
                assert searched >= 0
                for st, ids, vis, wdl, capped in finished:
                    n_rows, width = ids.shape
                    assert st.shape == (n_rows, STATE_BYTES) and st.dtype == np.uint8
                    assert ids.dtype == np.uint16 and vis.dtype == np.uint16
                    assert vis.shape == (n_rows, width)
                    assert wdl.shape == (n_rows, 3) and wdl.dtype == np.float32
                    assert np.all(vis.sum(axis=1) == cfg["visits"])
                    assert np.all((ids < N_ACTIONS) | (ids == N_ACTIONS))
                    assert np.allclose(wdl.sum(axis=1), 1.0, atol=1e-5)
                    assert np.all((wdl >= -1e-6) & (wdl <= 1.0 + 1e-6))
                    finished_games += 1
                    total_rows += n_rows
    finally:
        actors.close()
    assert finished_games >= 20, f"Expected >=20 finished games, got {finished_games}"
    print(f"  FortranActors end-to-end ({finished_games} games, {total_rows} rows) OK")


def main():
    lib = load_fortran_lib()
    setup_test_bindings(lib)
    print("Running Fortran parity tests:")
    test_perft(lib)
    test_actions(lib)
    test_differential_fuzz(lib)
    test_fortran_actors_e2e()
    print("ALL PARITY TESTS PASSED")


if __name__ == "__main__":
    main()
