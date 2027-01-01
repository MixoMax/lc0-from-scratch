#!/usr/bin/env python3
"""Run a chess tournament against reference engines and compute anchored Elo."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import re
import select
import signal
import subprocess
import sys
import time
from typing import Any

import chess
import chess.pgn

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_UCI_SCRIPT = REPO_ROOT / "uci.py"
DEFAULT_CHECKPOINT = (
    REPO_ROOT / "checkpoints" / "latest.pt"
    if (REPO_ROOT / "checkpoints" / "latest.pt").is_file()
    else REPO_ROOT / "latest.pt"
)

ORDO_PATH = "/usr/local/bin/ordo"
CUTECHESS_CLI_PATH = "/usr/bin/cutechess-cli"

# Empirically verified protocols and launch flags: (name, elo, path, protocol, extra_args)
elos = [
    ("FairyMax", 1920, "/usr/games/fairymax", "xboard", []),
    ("HoiChess", 1805, "/usr/games/hoichess", "xboard", ["--xboard"]),
    ("Sjeng", 2150, "/usr/games/sjeng", "xboard", []),
    ("Phalanx", 2610, "/usr/games/phalanx", "xboard", ["-l-"]),
    ("GNUChess", 2822, "/usr/games/gnuchess", "uci", ["--uci"]),
]

# 48 diverse, balanced standard chess openings (6-8 plies each in SAN).
# Stored as PGN lines because FairyMax reports setboard=0 and requires startpos replay.
BUILTIN_OPENINGS: list[tuple[str, str]] = [
    ("Ruy Lopez Morphy", "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6"),
    ("Ruy Lopez Berlin", "1. e4 e5 2. Nf3 Nc6 3. Bb5 Nf6 4. O-O Nxe4"),
    ("Italian Giuoco Piano", "1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6"),
    ("Italian Two Knights", "1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. d3 Be7"),
    ("Scotch Game", "1. e4 e5 2. Nf3 Nc6 3. d4 exd4 4. Nxd4 Bc5"),
    ("Petroff Defense", "1. e4 e5 2. Nf3 Nf6 3. Nxe5 d6 4. Nf3 Nxe4"),
    ("Four Knights Scotch", "1. e4 e5 2. Nf3 Nc6 3. Nc3 Nf6 4. d4 exd4"),
    ("Vienna Game", "1. e4 e5 2. Nc3 Nf6 3. Bc4 Nc6 4. d3 Na5"),
    ("Sicilian Najdorf", "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6"),
    ("Sicilian Classical", "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nc6"),
    ("Sicilian Dragon", "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 g6"),
    ("Sicilian Sveshnikov", "1. e4 c5 2. Nf3 Nc6 3. d4 cxd4 4. Nxd4 Nf6"),
    ("Sicilian Kan", "1. e4 c5 2. Nf3 e6 3. d4 cxd4 4. Nxd4 a6"),
    ("Sicilian Scheveningen", "1. e4 c5 2. Nf3 e6 3. d4 cxd4 4. Nxd4 Nc6"),
    ("Sicilian Alapin", "1. e4 c5 2. c3 Nf6 3. e5 Nd5 4. d4 cxd4"),
    ("Sicilian Rossolimo", "1. e4 c5 2. Nf3 Nc6 3. Bb5 g6 4. O-O Bg7"),
    ("Sicilian Closed", "1. e4 c5 2. Nc3 Nc6 3. g3 g6 4. Bg2 Bg7"),
    ("French Classical", "1. e4 e6 2. d4 d5 3. Nc3 Nf6 4. e5 Nfd7"),
    ("French Winawer", "1. e4 e6 2. d4 d5 3. Nc3 Bb4 4. e5 c5"),
    ("French Tarrasch", "1. e4 e6 2. d4 d5 3. Nd2 Nf6 4. e5 Nfd7"),
    ("French Advance", "1. e4 e6 2. d4 d5 3. e5 c5 4. c3 Nc6"),
    ("French Exchange", "1. e4 e6 2. d4 d5 3. exd5 exd5 4. Nf3 Nf6"),
    ("Caro-Kann Classical", "1. e4 c6 2. d4 d5 3. Nc3 dxe4 4. Nxe4 Bf5"),
    ("Caro-Kann Advance", "1. e4 c6 2. d4 d5 3. e5 Bf5 4. Nf3 e6"),
    ("Caro-Kann Panov", "1. e4 c6 2. d4 d5 3. exd5 cxd5 4. c4 Nf6"),
    ("Scandinavian Modern", "1. e4 d5 2. exd5 Qxd5 3. Nc3 Qa5 4. d4 Nf6"),
    ("Pirc Classical", "1. e4 d6 2. d4 Nf6 3. Nc3 g6 4. Nf3 Bg7"),
    ("Modern Defense", "1. e4 g6 2. d4 Bg7 3. Nc3 d6 4. Nf3 a6"),
    ("Alekhine Defense", "1. e4 Nf6 2. e5 Nd5 3. d4 d6 4. Nf3 g6"),
    ("QGD Orthodox", "1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7"),
    ("QGD Ragozin", "1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Nf3 Bb4"),
    ("QGA Classical", "1. d4 d5 2. c4 dxc4 3. Nf3 Nf6 4. e3 e6"),
    ("Slav Defense", "1. d4 d5 2. c4 c6 3. Nf3 Nf6 4. Nc3 dxc4"),
    ("Semi-Slav Defense", "1. d4 d5 2. c4 c6 3. Nf3 Nf6 4. Nc3 e6"),
    ("Nimzo-Indian Classical", "1. d4 Nf6 2. c4 e6 3. Nc3 Bb4 4. Qc2 O-O"),
    ("Nimzo-Indian Rubinstein", "1. d4 Nf6 2. c4 e6 3. Nc3 Bb4 4. e3 O-O"),
    ("Queens Indian", "1. d4 Nf6 2. c4 e6 3. Nf3 b6 4. g3 Ba6"),
    ("Kings Indian Classical", "1. d4 Nf6 2. c4 g6 3. Nc3 Bg7 4. e4 d6"),
    ("Grunfeld Exchange", "1. d4 Nf6 2. c4 g6 3. Nc3 d5 4. cxd5 Nxd5"),
    ("Modern Benoni", "1. d4 Nf6 2. c4 c5 3. d5 e6 4. Nc3 exd5"),
    ("Catalan Open", "1. d4 Nf6 2. c4 e6 3. g3 d5 4. Bg2 dxc4"),
    ("Catalan Closed", "1. d4 Nf6 2. c4 e6 3. g3 d5 4. Bg2 Be7"),
    ("London System", "1. d4 d5 2. Bf4 Nf6 3. e3 e6 4. Nf3 c5"),
    ("Trompowsky Attack", "1. d4 Nf6 2. Bg5 Ne4 3. Bf4 d5 4. e3 c5"),
    ("Dutch Stonewall", "1. d4 f5 2. g3 Nf6 3. Bg2 e6 4. Nf3 d5"),
    ("English Symmetrical", "1. c4 c5 2. Nc3 Nc6 3. g3 g6 4. Bg2 Bg7"),
    ("English Reversed Sicilian", "1. c4 e5 2. Nc3 Nf6 3. Nf3 Nc6 4. g3 d5"),
    ("Reti Opening", "1. Nf3 d5 2. c4 d4 3. e3 Nc6 4. exd4 Nxd4"),
]

ELO_SCALE_C = math.log(10.0) / 400.0
CHI2_95_1DF = 3.841458820694124
Z_95 = 1.959963984540054


def sanitize_name(raw: str) -> str:
    cleaned = re.sub(r'[",]', "_", raw).strip()
    return cleaned or "lc0"


def write_openings_pgn(path: Path) -> Path:
    """Write BUILTIN_OPENINGS as a clean PGN opening suite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = []
    for title, movetext in BUILTIN_OPENINGS:
        blocks.append(
            "\n".join(
                [
                    f'[Event "{title}"]',
                    '[Site "?"]',
                    '[Date "????.??.??"]',
                    '[Round "?"]',
                    '[White "?"]',
                    '[Black "?"]',
                    '[Result "*"]',
                    "",
                    f"{movetext} *",
                ]
            )
        )
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return path


def logistic_expected(rating: float, opponent_rating: float) -> float:
    x = ELO_SCALE_C * (opponent_rating - rating)
    if x >= 0.0:
        z = math.exp(-x)
        return z / (1.0 + z)
    z = math.exp(x)
    return 1.0 / (1.0 + z)


def log_expected(rating: float, opponent_rating: float) -> float:
    """Numerically stable log E(R, R_i)."""
    x = ELO_SCALE_C * (opponent_rating - rating)
    if x > 35.0:
        return -x - math.log1p(math.exp(-x))
    return -math.log1p(math.exp(x))


def log_one_minus_expected(rating: float, opponent_rating: float) -> float:
    """Numerically stable log (1 - E(R, R_i))."""
    x = ELO_SCALE_C * (rating - opponent_rating)
    if x > 35.0:
        return -x - math.log1p(math.exp(-x))
    return -math.log1p(math.exp(x))


def _bisect_monotone(fn, lo: float, hi: float, tol: float = 1e-9, max_iter: int = 200) -> float:
    """Find root of monotone fn on [lo, hi] where fn(lo) and fn(hi) have opposite signs."""
    f_lo = fn(lo)
    f_hi = fn(hi)
    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi
    increasing = f_hi > f_lo
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if abs(hi - lo) <= tol:
            return mid
        f_mid = fn(mid)
        if f_mid == 0.0:
            return mid
        if (f_mid < 0.0) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _solve_mle_rating(pairs: list[tuple[float, float, float]]) -> float | None:
    """Solve sum(n_i * E(R, R_i)) = sum(s_i) for R given (ref_elo, n_games, score)."""
    total_n = sum(n for _, n, _ in pairs)
    total_s = sum(s for _, _, s in pairs)
    if total_n <= 0 or total_s <= 0.0 or total_s >= total_n:
        return None
    min_r = min(r for r, n, _ in pairs if n > 0)
    max_r = max(r for r, n, _ in pairs if n > 0)
    lo = min_r - 2000.0
    hi = max_r + 2000.0

    def residual(rating: float) -> float:
        return sum(n * logistic_expected(rating, r_i) for r_i, n, _ in pairs) - total_s

    while residual(lo) > 0.0:
        lo -= 1000.0
    while residual(hi) < 0.0:
        hi += 1000.0
    return _bisect_monotone(residual, lo, hi, tol=1e-9)


def _log_likelihood(rating: float, opp_items: list[dict[str, Any]]) -> float:
    ll = 0.0
    for item in opp_items:
        r_i = item["ref_elo"]
        w = item["wins"]
        d = item["draws"]
        l = item["losses"]
        le = log_expected(rating, r_i)
        l1e = log_one_minus_expected(rating, r_i)
        # Standard logistic score likelihood: S = w + 0.5*d, F = l + 0.5*d
        ll += (w + 0.5 * d) * le + (l + 0.5 * d) * l1e
    return ll


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _single_opponent_implied_elo(ref_elo: float, wins: int, draws: int, losses: int) -> dict[str, Any]:
    n = wins + draws + losses
    score = wins + 0.5 * draws
    if n == 0:
        return {"elo": None, "bound": None, "text": "n/a"}
    if score == 0.0:
        # One-sided 95% upper bound: (1 - E)^n = 0.05 => E <= 1 - 0.05^(1/n)
        e_max = 1.0 - (0.05 ** (1.0 / n))
        bound = ref_elo - 400.0 * math.log10((1.0 / e_max) - 1.0)
        return {"elo": None, "bound": bound, "bound_type": "upper", "text": f"< {bound:.0f}"}
    if score == float(n):
        # One-sided 95% lower bound: E^n = 0.05 => E >= 0.05^(1/n)
        e_min = 0.05 ** (1.0 / n)
        bound = ref_elo - 400.0 * math.log10((1.0 / e_min) - 1.0)
        return {"elo": None, "bound": bound, "bound_type": "lower", "text": f"> {bound:.0f}"}
    p = score / n
    implied = ref_elo - 400.0 * math.log10((1.0 / p) - 1.0)
    return {"elo": implied, "bound": None, "text": f"{implied:.0f}"}


def compute_mle_elo(
    opponent_stats: dict[str, dict[str, Any]],
    ref_elos: dict[str, float],
    bootstrap_sims: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact fixed-anchor MLE Elo with Fisher, trinomial, profile-LR, and bootstrap CIs."""
    opp_items: list[dict[str, Any]] = []
    for name, st in opponent_stats.items():
        if name not in ref_elos:
            continue
        wins = int(st["wins"])
        draws = int(st["draws"])
        losses = int(st["losses"])
        n = wins + draws + losses
        if n <= 0:
            continue
        score = wins + 0.5 * draws
        opp_items.append(
            {
                "name": name,
                "ref_elo": float(ref_elos[name]),
                "games": n,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "score": score,
                "actual_pct": score / n,
                "draw_rate": draws / n,
                "outcomes": list(st.get("outcomes", [1.0] * wins + [0.5] * draws + [0.0] * losses)),
            }
        )
    opp_items.sort(key=lambda x: x["ref_elo"])

    total_games = sum(x["games"] for x in opp_items)
    total_score = sum(x["score"] for x in opp_items)
    total_wins = sum(x["wins"] for x in opp_items)
    total_draws = sum(x["draws"] for x in opp_items)
    total_losses = sum(x["losses"] for x in opp_items)

    base: dict[str, Any] = {
        "total_games": total_games,
        "total_score": total_score,
        "wins": total_wins,
        "draws": total_draws,
        "losses": total_losses,
        "score_pct": (total_score / total_games) if total_games else 0.0,
        "draw_rate": (total_draws / total_games) if total_games else 0.0,
        "elo": None,
        "bound_type": None,
        "bound_95": None,
        "fisher_se": None,
        "draw_adj_se": None,
        "wald_95_ci": None,
        "profile_95_ci": None,
        "bootstrap_sd": None,
        "bootstrap_95_ci": None,
        "bootstrap_sims": bootstrap_sims,
        "bootstrap_extreme_count": 0,
        "chi2": None,
        "chi2_df": max(0, len(opp_items) - 1),
        "per_opponent": [],
    }

    if total_games == 0:
        return base

    # Extreme overall results: 0% or 100% score -> exact one-sided 95% confidence bound.
    if total_score <= 0.0:
        min_r = min(x["ref_elo"] for x in opp_items)
        max_r = max(x["ref_elo"] for x in opp_items)
        target = math.log(0.05)

        def fn_zero(r: float) -> float:
            return sum(x["games"] * log_one_minus_expected(r, x["ref_elo"]) for x in opp_items) - target

        lo = min_r - 2000.0
        hi = max_r + 2000.0
        while fn_zero(lo) < 0.0:
            lo -= 1000.0
        while fn_zero(hi) > 0.0:
            hi += 1000.0
        bound = _bisect_monotone(fn_zero, lo, hi, tol=1e-9)
        base["bound_type"] = "upper"
        base["bound_95"] = bound
        base["per_opponent"] = [
            {
                **{k: v for k, v in x.items() if k != "outcomes"},
                "expected_pct": None,
                "residual_pct": None,
                "implied": _single_opponent_implied_elo(x["ref_elo"], x["wins"], x["draws"], x["losses"]),
            }
            for x in opp_items
        ]
        return base

    if total_score >= float(total_games):
        min_r = min(x["ref_elo"] for x in opp_items)
        max_r = max(x["ref_elo"] for x in opp_items)
        target = math.log(0.05)

        def fn_all(r: float) -> float:
            return sum(x["games"] * log_expected(r, x["ref_elo"]) for x in opp_items) - target

        lo = min_r - 2000.0
        hi = max_r + 2000.0
        while fn_all(lo) > 0.0:
            lo -= 1000.0
        while fn_all(hi) < 0.0:
            hi += 1000.0
        bound = _bisect_monotone(fn_all, lo, hi, tol=1e-9)
        base["bound_type"] = "lower"
        base["bound_95"] = bound
        base["per_opponent"] = [
            {
                **{k: v for k, v in x.items() if k != "outcomes"},
                "expected_pct": None,
                "residual_pct": None,
                "implied": _single_opponent_implied_elo(x["ref_elo"], x["wins"], x["draws"], x["losses"]),
            }
            for x in opp_items
        ]
        return base

    pairs = [(x["ref_elo"], float(x["games"]), float(x["score"])) for x in opp_items]
    r_hat = _solve_mle_rating(pairs)
    assert r_hat is not None

    # Fisher information & draw-adjusted (trinomial) SE
    info_sum = 0.0
    trinomial_var_sum = 0.0
    chi2 = 0.0
    per_opp = []
    for x in opp_items:
        e_i = logistic_expected(r_hat, x["ref_elo"])
        bernoulli_var = e_i * (1.0 - e_i)
        info_sum += x["games"] * bernoulli_var
        # Empirical trinomial variance per game: E(1-E) - 0.25 * draw_rate, floored at 0.01
        tri_var = max(0.01, bernoulli_var - 0.25 * x["draw_rate"])
        trinomial_var_sum += x["games"] * tri_var
        denom = max(1e-9, x["games"] * bernoulli_var)
        chi2 += ((x["score"] - x["games"] * e_i) ** 2) / denom
        per_opp.append(
            {
                **{k: v for k, v in x.items() if k != "outcomes"},
                "expected_pct": e_i,
                "residual_pct": x["actual_pct"] - e_i,
                "implied": _single_opponent_implied_elo(x["ref_elo"], x["wins"], x["draws"], x["losses"]),
            }
        )

    fisher_se = 1.0 / (ELO_SCALE_C * math.sqrt(max(1e-12, info_sum)))
    draw_adj_se = math.sqrt(trinomial_var_sum) / (ELO_SCALE_C * max(1e-12, info_sum))
    wald_95_ci = (r_hat - Z_95 * draw_adj_se, r_hat + Z_95 * draw_adj_se)

    # Profile-likelihood 95% CI: 2 * (ll(r_hat) - ll(r)) = chi2_{1, 0.95}
    ll_max = _log_likelihood(r_hat, opp_items)

    def lr_diff(r: float) -> float:
        return 2.0 * (ll_max - _log_likelihood(r, opp_items)) - CHI2_95_1DF

    step_lo = max(50.0, 2.0 * fisher_se)
    lo_bound = r_hat - step_lo
    while lr_diff(lo_bound) < 0.0:
        lo_bound -= step_lo
        step_lo *= 1.5
    ci_lo = _bisect_monotone(lr_diff, lo_bound, r_hat, tol=1e-7)

    step_hi = max(50.0, 2.0 * fisher_se)
    hi_bound = r_hat + step_hi
    while lr_diff(hi_bound) < 0.0:
        hi_bound += step_hi
        step_hi *= 1.5
    ci_hi = _bisect_monotone(lr_diff, r_hat, hi_bound, tol=1e-7)

    # Stratified nonparametric bootstrap (resample outcomes within each opponent)
    rng = random.Random(seed)
    boot_vals: list[float] = []
    extreme_low = 0
    extreme_high = 0
    if bootstrap_sims > 0:
        opp_outcomes = [(x["ref_elo"], x["outcomes"]) for x in opp_items]
        for _ in range(bootstrap_sims):
            b_pairs: list[tuple[float, float, float]] = []
            b_score = 0.0
            b_n = 0.0
            for ref_r, outcomes in opp_outcomes:
                k = len(outcomes)
                s = sum(rng.choices(outcomes, k=k))
                b_pairs.append((ref_r, float(k), s))
                b_score += s
                b_n += k
            if b_score <= 0.0:
                extreme_low += 1
            elif b_score >= b_n:
                extreme_high += 1
            else:
                r_b = _solve_mle_rating(b_pairs)
                if r_b is not None:
                    boot_vals.append(r_b)

    boot_vals.sort()
    boot_sd: float | None = None
    boot_ci: tuple[float, float] | None = None
    if len(boot_vals) >= 2:
        mean_b = sum(boot_vals) / len(boot_vals)
        var_b = sum((v - mean_b) ** 2 for v in boot_vals) / (len(boot_vals) - 1)
        boot_sd = math.sqrt(var_b)
    if bootstrap_sims > 0 and len(boot_vals) >= 20:
        # Include any all-loss / all-win replicates at -inf / +inf tails
        all_samples = (
            [float("-inf")] * extreme_low + boot_vals + [float("inf")] * extreme_high
        )
        lo_q = _quantile(all_samples, 0.025)
        hi_q = _quantile(all_samples, 0.975)
        boot_ci = (lo_q, hi_q)

    base.update(
        {
            "elo": r_hat,
            "fisher_se": fisher_se,
            "draw_adj_se": draw_adj_se,
            "wald_95_ci": wald_95_ci,
            "profile_95_ci": (ci_lo, ci_hi),
            "bootstrap_sd": boot_sd,
            "bootstrap_95_ci": boot_ci,
            "bootstrap_extreme_count": extreme_low + extreme_high,
            "chi2": chi2,
            "per_opponent": per_opp,
        }
    )
    return base


def preflight_engine(
    name: str,
    cmd: str,
    extra_args: list[str],
    proto: str,
    timeout: float = 15.0,
) -> tuple[bool, str]:
    """Verify engine binary exists and responds cleanly to its protocol handshake."""
    cmd_path = Path(cmd)
    if not cmd_path.exists():
        return False, f"executable not found: {cmd}"
    if not os.access(cmd, os.X_OK):
        return False, f"not executable: {cmd}"

    full_cmd = [cmd, *extra_args]
    proc: subprocess.Popen[bytes] | None = None
    output_chunks: list[bytes] = []
    try:
        proc = subprocess.Popen(
            full_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        assert proc.stdin is not None and proc.stdout is not None
        out_fd = proc.stdout.fileno()

        if proto == "uci":
            proc.stdin.write(b"uci\n")
            proc.stdin.flush()
            deadline = time.monotonic() + timeout
            seen_ok = False
            buf = b""
            while time.monotonic() < deadline:
                rem = max(0.05, deadline - time.monotonic())
                ready, _, _ = select.select([out_fd], [], [], rem)
                if not ready:
                    continue
                chunk = os.read(out_fd, 65536)
                if not chunk:
                    break
                output_chunks.append(chunk)
                buf += chunk
                if b"uciok" in buf:
                    seen_ok = True
                    break
            try:
                proc.stdin.write(b"quit\n")
                proc.stdin.flush()
            except OSError:
                pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=2.0)
            if not seen_ok:
                text = b"".join(output_chunks).decode("utf-8", errors="replace").strip()
                return False, f"did not emit 'uciok' (exit={proc.returncode}): {text[:240]}"
            return True, "uciok"

        if proto == "xboard":
            proc.stdin.write(b"xboard\nprotover 2\n")
            proc.stdin.flush()
            deadline = time.monotonic() + min(timeout, 3.0)
            buf = b""
            done = False
            while time.monotonic() < deadline:
                rem = max(0.05, min(0.5, deadline - time.monotonic()))
                ready, _, _ = select.select([out_fd], [], [], rem)
                if not ready:
                    if proc.poll() is not None:
                        break
                    continue
                chunk = os.read(out_fd, 65536)
                if not chunk:
                    break
                output_chunks.append(chunk)
                buf += chunk
                if b"done=1" in buf:
                    done = True
                    break
            exited_early = proc.poll() is not None
            rc = proc.returncode
            try:
                if not exited_early:
                    proc.stdin.write(b"quit\n")
                    proc.stdin.flush()
            except OSError:
                pass
            if not exited_early:
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=2.0)
            text = b"".join(output_chunks).decode("utf-8", errors="replace").strip()
            if exited_early and not done:
                hint = ""
                if ".sjeng" in text.lower() or "read-only file system" in text.lower():
                    hint = " [Sjeng requires writable ~/.sjeng/ on first run]"
                first_err = text.splitlines()[-1] if text else "no output"
                return False, f"exited early with code {rc}: {first_err[:200]}{hint}"
            if b"feature " in buf or not exited_early:
                tag = "feature done=1" if done else "xboard alive"
                return True, tag
            return False, f"unexpected xboard output (code={rc}): {text[:200]}"

        return False, f"unknown protocol: {proto}"
    except Exception as exc:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        return False, f"exception: {exc}"


def run_preflight(
    opponents: list[tuple[str, int, str, str, list[str]]],
    lc0_name: str,
    lc0_args: list[str] | None,
    check_lc0: bool = True,
) -> bool:
    """Run protocol handshake checks across selected engines and report results."""
    print("Engine Preflight Checks:")
    all_ok = True
    checks: list[tuple[str, str, list[str], str]] = []
    if check_lc0 and lc0_args is not None:
        checks.append((lc0_name, sys.executable, lc0_args, "uci"))
    for name, _elo, path, proto, extra_args in opponents:
        checks.append((name, path, extra_args, proto))

    for name, cmd, extra_args, proto in checks:
        ok, detail = preflight_engine(name, cmd, extra_args, proto)
        status = "OK  " if ok else "FAIL"
        print(f"  [{status}] {name:<18} ({proto:<6}): {detail}")
        if not ok:
            all_ok = False
    print("")
    return all_ok


def build_lc0_args(args: argparse.Namespace) -> list[str]:
    ckpt = str(Path(args.checkpoint).resolve())
    lc0_args = [
        str(DEFAULT_UCI_SCRIPT),
        ckpt,
        "--engine",
        args.engine,
        "--device",
        args.device,
        "--x-threads",
        str(args.threads),
    ]
    if args.batch is not None:
        lc0_args.extend(["--x-batch", str(args.batch)])
    return lc0_args


def build_cutechess_command(
    args: argparse.Namespace,
    lc0_name: str,
    lc0_args: list[str],
    opponents: list[tuple[str, int, str, str, list[str]]],
    pgn_path: Path,
    openings_path: Path | None,
    openings_format: str | None,
) -> list[str]:
    event_name = f"{lc0_name} anchored Elo tournament"
    cmd = [
        CUTECHESS_CLI_PATH,
        "-tournament",
        args.tournament,
    ]
    if args.tournament == "gauntlet":
        cmd.extend(["-seeds", "1"])
    cmd.extend(["-event", event_name])

    # Target engine first (seed 1 in gauntlet).
    cmd.extend(["-engine", f"name={lc0_name}", f"cmd={sys.executable}"])
    for a in lc0_args:
        cmd.append(f"arg={a}")
    cmd.extend(["proto=uci", "restart=off"])

    # Reference engines.
    for name, _elo, path, proto, extra_args in opponents:
        cmd.extend(["-engine", f"name={name}", f"cmd={path}"])
        for a in extra_args:
            cmd.append(f"arg={a}")
        cmd.extend([f"proto={proto}", "restart=auto"])

    # Shared time control applied identically to all engines.
    cmd.append("-each")
    if args.st is not None:
        cmd.append(f"st={args.st}")
    else:
        cmd.append(f"tc={args.tc}")
    cmd.append(f"timemargin={args.timemargin}")

    if openings_path is not None and openings_format is not None:
        cmd.extend(
            [
                "-openings",
                f"file={openings_path}",
                f"format={openings_format}",
                "order=random",
                "policy=round",
                "-repeat",
            ]
        )

    cmd.extend(
        [
            "-games",
            "2",
            "-rounds",
            str(args.games // 2),
            "-concurrency",
            str(args.concurrency),
            "-srand",
            str(args.seed),
            "-recover",
        ]
    )

    if not args.no_adjudicate:
        cmd.extend(
            [
                "-draw",
                "movenumber=40",
                "movecount=8",
                "score=15",
                "-resign",
                "movecount=5",
                "score=800",
                "twosided=true",
            ]
        )
    if args.maxmoves > 0:
        cmd.extend(["-maxmoves", str(args.maxmoves)])

    cmd.extend(
        [
            "-pgnout",
            str(pgn_path),
            "fi",
            "-ratinginterval",
            str(max(2, len(opponents))),
        ]
    )
    if args.debug_engines:
        cmd.append("-debug")
    return cmd


def run_cutechess(cmd: list[str]) -> tuple[int, bool]:
    """Run cutechess-cli streaming output live; handle Ctrl+C gracefully."""
    print("Launching cutechess-cli:")
    print("  " + " ".join(cmd))
    print("", flush=True)

    interrupted = False
    proc = subprocess.Popen(cmd)
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted by user; stopping cutechess-cli and analyzing finished games...", flush=True)
        try:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        rc = proc.returncode if proc.returncode is not None else 130
    return rc, interrupted


def parse_pgn_results(
    pgn_path: Path,
    target_name: str | None,
    ref_elos: dict[str, float],
) -> dict[str, Any]:
    """Stream PGN headers and aggregate game outcomes for target_name vs anchors."""
    if not pgn_path.is_file():
        return {
            "target_name": target_name or "",
            "games_completed": 0,
            "games_incomplete": 0,
            "opponent_stats": {},
            "white_games": 0,
            "white_score": 0.0,
            "black_games": 0,
            "black_score": 0.0,
            "terminations": {},
            "target_terminations": {},
            "problem_terminations": {},
            "players": [],
        }

    raw_games: list[dict[str, str]] = []
    player_counts: Counter[str] = Counter()
    incomplete = 0

    with pgn_path.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            headers = chess.pgn.read_headers(f)
            if headers is None:
                break
            res = headers.get("Result", "*").strip()
            if res not in ("1-0", "0-1", "1/2-1/2"):
                incomplete += 1
                continue
            w = headers.get("White", "?").strip()
            b = headers.get("Black", "?").strip()
            term = headers.get("Termination", "normal").strip()
            ply = headers.get("PlyCount", "0").strip()
            raw_games.append({"white": w, "black": b, "result": res, "termination": term, "ply": ply})
            player_counts[w] += 1
            player_counts[b] += 1

    resolved_target = target_name
    if not resolved_target:
        non_refs = [p for p, _ in player_counts.most_common() if p not in ref_elos]
        if non_refs:
            resolved_target = non_refs[0]
        elif player_counts:
            resolved_target = player_counts.most_common(1)[0][0]
        else:
            resolved_target = ""

    opp_stats: dict[str, dict[str, Any]] = {}
    terminations: Counter[str] = Counter()
    target_terminations: Counter[str] = Counter()
    problem_terminations: Counter[str] = Counter()
    white_games = 0
    white_score = 0.0
    black_games = 0
    black_score = 0.0
    target_total_games = 0

    for g in raw_games:
        terminations[g["termination"]] += 1
        w, b, res = g["white"], g["black"], g["result"]
        if resolved_target not in (w, b):
            continue
        target_total_games += 1
        target_terminations[g["termination"]] += 1
        term_lower = g["termination"].lower()
        if any(k in term_lower for k in ("forfeit", "time", "illegal", "disconnect", "crash", "error", "abandoned")):
            problem_terminations[g["termination"]] += 1

        if w == resolved_target:
            opp = b
            score = 1.0 if res == "1-0" else (0.5 if res == "1/2-1/2" else 0.0)
            white_games += 1
            white_score += score
            is_white = True
        else:
            opp = w
            score = 1.0 if res == "0-1" else (0.5 if res == "1/2-1/2" else 0.0)
            black_games += 1
            black_score += score
            is_white = False

        st = opp_stats.setdefault(
            opp,
            {
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "outcomes": [],
                "as_white_games": 0,
                "as_white_score": 0.0,
                "as_black_games": 0,
                "as_black_score": 0.0,
            },
        )
        st["outcomes"].append(score)
        if score == 1.0:
            st["wins"] += 1
        elif score == 0.5:
            st["draws"] += 1
        else:
            st["losses"] += 1
        if is_white:
            st["as_white_games"] += 1
            st["as_white_score"] += score
        else:
            st["as_black_games"] += 1
            st["as_black_score"] += score

    return {
        "target_name": resolved_target,
        "games_completed": len(raw_games),
        "target_games": target_total_games,
        "games_incomplete": incomplete,
        "opponent_stats": opp_stats,
        "white_games": white_games,
        "white_score": white_score,
        "black_games": black_games,
        "black_score": black_score,
        "terminations": dict(terminations),
        "target_terminations": dict(target_terminations),
        "problem_terminations": dict(problem_terminations),
        "players": sorted(player_counts.keys()),
    }


def run_ordo(
    pgn_path: Path,
    anchors: dict[str, float],
    out_dir: Path,
    target_name: str,
    ordo_sims: int = 1000,
    ordo_cpus: int | None = None,
) -> dict[str, Any]:
    """Run Ordo with multi-anchors, retrying with -G if disconnected groups occur."""
    result: dict[str, Any] = {
        "available": Path(ORDO_PATH).is_file(),
        "ok": False,
        "used_force_G": False,
        "returncode": None,
        "target_rating": None,
        "target_error": None,
        "ratings": [],
        "dropped_anchors": [],
        "anchors_csv": None,
        "ordo_txt": None,
        "ordo_csv": None,
        "ordo_h2h": None,
        "error": None,
    }
    if not result["available"]:
        result["error"] = f"ordo not found at {ORDO_PATH}"
        return result
    if not anchors:
        result["error"] = "no reference anchors present in PGN"
        return result

    out_dir.mkdir(parents=True, exist_ok=True)
    anchors_csv = out_dir / "anchors.csv"
    ordo_txt = out_dir / "ordo.txt"
    ordo_csv = out_dir / "ordo.csv"
    ordo_h2h = out_dir / "ordo_h2h.txt"
    cpus = ordo_cpus or max(1, min(8, os.cpu_count() or 1))

    anchors_lines = [f'"{sanitize_name(name)}",{elo}' for name, elo in sorted(anchors.items())]
    anchors_csv.write_text("\n".join(anchors_lines) + "\n", encoding="utf-8")

    result["anchors_csv"] = str(anchors_csv)
    result["ordo_txt"] = str(ordo_txt)
    result["ordo_csv"] = str(ordo_csv)
    result["ordo_h2h"] = str(ordo_h2h)

    def _invoke(force_g: bool) -> subprocess.CompletedProcess[str]:
        cmd = [
            ORDO_PATH,
            "-q",
            "--no-warnings",
        ]
        if force_g:
            cmd.append("-G")
        cmd.extend(
            [
                "-m",
                str(anchors_csv),
                "-p",
                str(pgn_path),
                "-s",
                str(ordo_sims),
                "-n",
                str(cpus),
                "-o",
                str(ordo_txt),
                "-c",
                str(ordo_csv),
                "-j",
                str(ordo_h2h),
            ]
        )
        return subprocess.run(cmd, capture_output=True, text=True)

    proc = _invoke(force_g=False)
    if proc.returncode != 0:
        result["used_force_G"] = True
        proc = _invoke(force_g=True)

    result["returncode"] = proc.returncode
    if proc.returncode != 0 or not ordo_csv.is_file():
        combined = (proc.stderr + "\n" + proc.stdout).strip()
        result["error"] = f"ordo exited with code {proc.returncode}: {combined[:300]}"
        return result

    present_players: set[str] = set()
    ratings_rows: list[dict[str, Any]] = []
    with ordo_csv.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            player = (row.get("PLAYER") or "").strip()
            if not player:
                continue
            present_players.add(player)
            try:
                rating = float(row["RATING"])
            except (KeyError, ValueError, TypeError):
                rating = None
            try:
                error = float(row["ERROR"])
            except (KeyError, ValueError, TypeError):
                error = None
            try:
                points = float(row["POINTS"])
            except (KeyError, ValueError, TypeError):
                points = None
            try:
                played = int(float(row["PLAYED"]))
            except (KeyError, ValueError, TypeError):
                played = None
            ratings_rows.append(
                {
                    "player": player,
                    "rating": rating,
                    "error": error,
                    "points": points,
                    "played": played,
                }
            )
            if player == target_name:
                result["target_rating"] = rating
                result["target_error"] = error

    dropped: list[str] = []
    for anchor_name in sorted(anchors.keys()):
        if anchor_name not in present_players:
            dropped.append(anchor_name)
    if ordo_h2h.is_file():
        h2h_text = ordo_h2h.read_text(encoding="utf-8", errors="replace")
        for line in h2h_text.splitlines():
            if "Removed from calculation" in line:
                m = re.match(r"^\s*\d+\s+(.+?)\s*:Removed from calculation", line)
                if m:
                    name = m.group(1).strip()
                    if name in anchors and name not in dropped:
                        dropped.append(name)

    result["ratings"] = ratings_rows
    result["dropped_anchors"] = dropped
    result["ok"] = True
    return result


def fmt_ci(ci: tuple[float, float] | None) -> str:
    if ci is None:
        return "n/a"
    lo, hi = ci
    lo_s = "-inf" if math.isinf(lo) and lo < 0 else f"{lo:.1f}"
    hi_s = "+inf" if math.isinf(hi) and hi > 0 else f"{hi:.1f}"
    return f"[{lo_s}, {hi_s}]"


def print_report(
    config: dict[str, Any],
    parsed: dict[str, Any],
    mle: dict[str, Any],
    ordo: dict[str, Any],
    paths: dict[str, str | None],
) -> None:
    print("\n" + "=" * 76)
    print("TOURNAMENT ELO REPORT")
    print("=" * 76)
    print(f"Engine Under Test : {parsed['target_name']}")
    if config.get("checkpoint"):
        print(f"Checkpoint        : {config['checkpoint']}")
    print(f"Time Control      : {config['time_control']} (shared equally by all engines)")
    print(f"Format            : {config['tournament']} | Games/pair: {config.get('games_per_pair', 'n/a')}")
    if config.get("threads") is not None:
        print(
            f"Hardware          : lc0 threads={config['threads']}, "
            f"concurrency={config.get('concurrency', 'n/a')}, device={config.get('device', 'cpu')}"
        )
    print(
        f"Games Finished    : {parsed['target_games']} for {parsed['target_name']} "
        f"({parsed['games_completed']} total in PGN, {parsed['games_incomplete']} incomplete skipped)"
    )

    print("\n--- Primary Elo Estimate (Exact Fixed-Anchor MLE, uses ALL games) ---")
    if mle["total_games"] == 0:
        print("  No completed games against reference anchors.")
    elif mle["elo"] is not None:
        print(f"  MLE Elo                : {mle['elo']:.1f}")
        print(f"  Profile-LR 95% CI      : {fmt_ci(mle['profile_95_ci'])}")
        print(
            f"  Draw-adjusted SE       : +/- {mle['draw_adj_se']:.1f} "
            f"(Wald 95% CI: {fmt_ci(mle['wald_95_ci'])})"
        )
        print(f"  Fisher (binomial) SE   : +/- {mle['fisher_se']:.1f}")
        if mle["bootstrap_95_ci"] is not None:
            sd_txt = f"SD={mle['bootstrap_sd']:.1f}" if mle["bootstrap_sd"] is not None else "SD=n/a"
            ext_txt = (
                f" ({mle['bootstrap_extreme_count']} extreme resamples)"
                if mle["bootstrap_extreme_count"]
                else ""
            )
            print(f"  Bootstrap 95% CI       : {fmt_ci(mle['bootstrap_95_ci'])} ({sd_txt}, n={mle['bootstrap_sims']}{ext_txt})")
        print(
            f"  Overall Score          : {mle['total_score']:.1f}/{mle['total_games']} "
            f"({100.0 * mle['score_pct']:.1f}%)  [+{mle['wins']} ={mle['draws']} -{mle['losses']}]  "
            f"Draw rate: {100.0 * mle['draw_rate']:.1f}%"
        )
        if mle["chi2_df"] > 0 and mle["chi2"] is not None:
            print(f"  Goodness-of-fit chi2   : {mle['chi2']:.2f} (df={mle['chi2_df']})")
    else:
        btype = mle["bound_type"]
        sym = "<" if btype == "upper" else ">"
        pct = 100.0 * mle["score_pct"]
        print(
            f"  Overall Score          : {mle['total_score']:.1f}/{mle['total_games']} "
            f"({pct:.1f}%) — extreme result; MLE is unbounded."
        )
        print(f"  One-sided 95% Bound    : Elo {sym} {mle['bound_95']:.1f}")

    print("\n--- Ordo Multi-Anchor Estimate ---")
    if not ordo["ok"]:
        print(f"  Ordo unavailable/failed: {ordo.get('error')}")
    else:
        if ordo["target_rating"] is not None:
            err_txt = f" +/- {ordo['target_error']:.1f}" if ordo["target_error"] is not None else ""
            g_note = " (with -G for disconnected groups)" if ordo["used_force_G"] else ""
            print(f"  Ordo Rating            : {ordo['target_rating']:.1f}{err_txt}{g_note}")
        else:
            print(
                f"  Ordo Rating            : target '{parsed['target_name']}' not rated "
                "(likely 0% or 100% score against remaining connected anchors)."
            )
        if ordo["dropped_anchors"]:
            dropped_str = ", ".join(ordo["dropped_anchors"])
            print(
                f"  WARNING                : Ordo dropped 0%/100% anchor(s): {dropped_str}. "
                "Prefer the Fixed-Anchor MLE above because it uses all games."
            )

    if mle["per_opponent"]:
        print("\n--- Per-Opponent Breakdown ---")
        print(
            f"  {'Opponent':<14} {'Ref':>6} {'G':>4} {'W-D-L':>10} "
            f"{'Actual':>8} {'Expect':>8} {'Resid':>8} {'Implied':>8}"
        )
        for row in mle["per_opponent"]:
            wdl = f"{row['wins']}-{row['draws']}-{row['losses']}"
            exp_s = f"{100.0 * row['expected_pct']:.1f}%" if row["expected_pct"] is not None else "n/a"
            res_s = f"{100.0 * row['residual_pct']:+.1f}%" if row["residual_pct"] is not None else "n/a"
            print(
                f"  {row['name']:<14} {row['ref_elo']:>6.0f} {row['games']:>4d} {wdl:>10} "
                f"{100.0 * row['actual_pct']:>7.1f}% {exp_s:>8} {res_s:>8} {row['implied']['text']:>8}"
            )

    print("\n--- Color Split ---")
    wg, ws = parsed["white_games"], parsed["white_score"]
    bg, bs = parsed["black_games"], parsed["black_score"]
    w_pct = f"{100.0 * ws / wg:.1f}%" if wg else "n/a"
    b_pct = f"{100.0 * bs / bg:.1f}%" if bg else "n/a"
    print(f"  As White : {ws:.1f}/{wg} ({w_pct})")
    print(f"  As Black : {bs:.1f}/{bg} ({b_pct})")

    if parsed["target_terminations"]:
        print("\n--- Game Terminations ---")
        for term, cnt in sorted(parsed["target_terminations"].items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  {term:<32} : {cnt}")
    if parsed["problem_terminations"]:
        print("  WARNING: Abnormal terminations detected (forfeits/crashes/illegal moves):")
        for term, cnt in sorted(parsed["problem_terminations"].items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"    - {term}: {cnt}")

    print("\n--- Output Files ---")
    for label, p in paths.items():
        if p:
            print(f"  {label:<14} : {p}")
    print("=" * 76)


def save_json_summary(
    json_path: Path,
    config: dict[str, Any],
    parsed: dict[str, Any],
    mle: dict[str, Any],
    ordo: dict[str, Any],
    paths: dict[str, str | None],
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    # Strip raw per-game outcome arrays from JSON summary to keep output compact.
    opp_summary = {
        name: {k: v for k, v in st.items() if k != "outcomes"}
        for name, st in parsed["opponent_stats"].items()
    }
    payload = {
        "config": config,
        "games": {
            **{k: v for k, v in parsed.items() if k != "opponent_stats"},
            "opponent_stats": opp_summary,
        },
        "mle": mle,
        "ordo": ordo,
        "paths": paths,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_threads = min(4, max(1, (os.cpu_count() or 1) // 2))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=None,
        help=f"Path to model checkpoint (.pt) (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Engine name in PGN/Ordo (default: lc0-<checkpoint stem>)",
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "fortran", "python"),
        default="auto",
        help="Search engine backend passed to uci.py (default: auto)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device passed to uci.py (default: cpu)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=default_threads,
        help=f"Threads passed to uci.py as --x-threads (default: {default_threads})",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="Optional search batch size passed to uci.py as --x-batch",
    )

    tc_group = parser.add_mutually_exclusive_group()
    tc_group.add_argument(
        "--tc",
        type=str,
        default="120+1",
        help="Shared time control in cutechess format (default: 120+1, CCRL Blitz 2+1)",
    )
    tc_group.add_argument(
        "--st",
        type=float,
        default=None,
        help="Shared fixed seconds per move (mutually exclusive with --tc; note Sjeng uses non-standard centiseconds)",
    )
    parser.add_argument(
        "--timemargin",
        type=int,
        default=100,
        help="Allowed clock margin in ms for all engines (default: 100)",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=10,
        help="Even number of games per opponent pair (default: 10)",
    )
    parser.add_argument(
        "--tournament",
        choices=("gauntlet", "round-robin"),
        default="gauntlet",
        help="Tournament format (default: gauntlet)",
    )
    parser.add_argument(
        "--opponents",
        nargs="+",
        default=None,
        help="Subset of reference engines to play (case-insensitive; default: all 5)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Max concurrent games (default: auto-sized from CPU count and --threads)",
    )
    parser.add_argument(
        "--openings",
        type=Path,
        default=None,
        help="Optional external PGN or EPD opening suite",
    )
    parser.add_argument(
        "--no-openings",
        action="store_true",
        help="Start every game from the initial position without an opening suite",
    )
    parser.add_argument(
        "--maxmoves",
        type=int,
        default=200,
        help="Adjudicate draw after N full moves (0 disables, default: 200)",
    )
    parser.add_argument(
        "--no-adjudicate",
        action="store_true",
        help="Disable draw and resign score adjudication",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for cutechess-cli opening order and bootstrap (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for PGN, Ordo outputs, and summary JSON",
    )
    parser.add_argument(
        "--pgn-out",
        type=Path,
        default=None,
        help="Override output PGN path",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Override output summary JSON path",
    )
    parser.add_argument(
        "--ordo-sims",
        type=int,
        default=1000,
        help="Ordo error simulation count (default: 1000)",
    )
    parser.add_argument(
        "--bootstrap-sims",
        type=int,
        default=2000,
        help="Stratified bootstrap resamples for MLE CI (default: 2000)",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Verify engine protocol handshakes and exit without playing",
    )
    parser.add_argument(
        "--analyze-only",
        type=Path,
        default=None,
        help="Skip playing and compute Elo/Ordo directly from an existing PGN file",
    )
    parser.add_argument(
        "--debug-engines",
        action="store_true",
        help="Pass -debug to cutechess-cli to print engine I/O",
    )
    return parser.parse_args(argv)


def select_opponents(names: list[str] | None) -> list[tuple[str, int, str, str, list[str]]]:
    if not names:
        return list(elos)
    by_lower = {entry[0].lower(): entry for entry in elos}
    selected = []
    seen = set()
    for raw in names:
        key = raw.lower()
        if key not in by_lower:
            valid = ", ".join(entry[0] for entry in elos)
            raise SystemExit(f"Unknown opponent '{raw}'. Valid options: {valid}")
        if key not in seen:
            seen.add(key)
            selected.append(by_lower[key])
    return selected


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ref_elos = {name: float(elo) for name, elo, _path, _proto, _extra in elos}

    if args.games <= 0 or args.games % 2 != 0:
        raise SystemExit("--games must be a positive even integer (for balanced White/Black colors).")
    if args.threads < 1:
        raise SystemExit("--threads must be >= 1.")
    if args.batch is not None and args.batch < 1:
        raise SystemExit("--batch must be >= 1.")
    if args.timemargin < 0:
        raise SystemExit("--timemargin must be >= 0.")
    if args.maxmoves < 0:
        raise SystemExit("--maxmoves must be >= 0.")
    if args.st is not None:
        args.tc = None

    opponents = select_opponents(args.opponents)
    cpu_count = os.cpu_count() or 1
    if args.concurrency is None:
        args.concurrency = max(1, min(4, cpu_count // (args.threads + 1)))
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1.")

    time_control_label = f"st={args.st}" if args.st is not None else f"tc={args.tc}"

    # Analyze-only mode: skip cutechess-cli and run MLE + Ordo on existing PGN.
    if args.analyze_only is not None:
        pgn_path = args.analyze_only.resolve()
        if not pgn_path.is_file():
            raise SystemExit(f"PGN file not found: {pgn_path}")
        out_dir = (args.output_dir or pgn_path.parent).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = (args.json_out or (out_dir / "summary.json")).resolve()

        parsed = parse_pgn_results(pgn_path, args.name, ref_elos)
        anchors_in_pgn = {
            name: ref_elos[name]
            for name in parsed["players"]
            if name in ref_elos and name != parsed["target_name"]
        }
        mle = compute_mle_elo(
            parsed["opponent_stats"],
            ref_elos,
            bootstrap_sims=args.bootstrap_sims,
            seed=args.seed,
        )
        ordo = run_ordo(
            pgn_path=pgn_path,
            anchors=anchors_in_pgn,
            out_dir=out_dir,
            target_name=parsed["target_name"],
            ordo_sims=args.ordo_sims,
        )
        config = {
            "mode": "analyze-only",
            "checkpoint": None,
            "time_control": time_control_label,
            "tournament": args.tournament,
            "games_per_pair": None,
            "seed": args.seed,
        }
        paths = {
            "pgn": str(pgn_path),
            "ordo_txt": ordo.get("ordo_txt"),
            "ordo_csv": ordo.get("ordo_csv"),
            "ordo_h2h": ordo.get("ordo_h2h"),
            "summary_json": str(json_path),
        }
        save_json_summary(json_path, config, parsed, mle, ordo, paths)
        print_report(config, parsed, mle, ordo, paths)
        return 0

    # Resolve checkpoint and target engine name.
    checkpoint = (args.checkpoint or DEFAULT_CHECKPOINT).resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    if not DEFAULT_UCI_SCRIPT.is_file():
        raise SystemExit(f"uci.py not found: {DEFAULT_UCI_SCRIPT}")
    args.checkpoint = checkpoint

    lc0_name = sanitize_name(args.name or f"lc0-{checkpoint.stem}")
    lc0_args = build_lc0_args(args)

    # Preflight-only mode.
    if args.preflight_only:
        ok = run_preflight(opponents, lc0_name, lc0_args, check_lc0=True)
        return 0 if ok else 1

    # Verify required tools exist.
    if not Path(CUTECHESS_CLI_PATH).is_file():
        raise SystemExit(f"cutechess-cli not found at {CUTECHESS_CLI_PATH}")

    # Helpful warnings before starting the tournament.
    if args.concurrency * (args.threads + 1) > cpu_count:
        print(
            f"WARNING: concurrency ({args.concurrency}) * (threads ({args.threads}) + 1) "
            f"= {args.concurrency * (args.threads + 1)} exceeds {cpu_count} logical CPUs; "
            "CPU contention may distort engine clock performance."
        )
    if args.st is not None and any(o[0] == "Sjeng" for o in opponents):
        print(
            "WARNING: Sjeng interprets XBoard 'st' in centiseconds rather than seconds; "
            "prefer --tc (e.g. --tc 120+1) when playing Sjeng."
        )
    if args.openings is not None and not args.no_openings:
        if not args.openings.is_file():
            raise SystemExit(f"Openings file not found: {args.openings}")
        if args.openings.suffix.lower() == ".epd" and any(o[0] == "FairyMax" for o in opponents):
            print(
                "WARNING: FairyMax reports setboard=0 in XBoard; EPD openings may fail. "
                "Use a PGN opening suite instead."
            )

    # Fast reference-engine preflight before launching cutechess-cli.
    if not run_preflight(opponents, lc0_name, lc0_args, check_lc0=False):
        raise SystemExit("One or more reference engines failed preflight. Fix or exclude them with --opponents.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (args.output_dir or (SCRIPT_DIR / "tournaments" / f"{timestamp}_{lc0_name}")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = (args.pgn_out or (out_dir / "games.pgn")).resolve()
    json_path = (args.json_out or (out_dir / "summary.json")).resolve()

    openings_path: Path | None = None
    openings_format: str | None = None
    if not args.no_openings:
        if args.openings is not None:
            openings_path = args.openings.resolve()
            openings_format = "epd" if openings_path.suffix.lower() == ".epd" else "pgn"
        else:
            openings_path = write_openings_pgn(out_dir / "openings.pgn")
            openings_format = "pgn"

    cmd = build_cutechess_command(
        args=args,
        lc0_name=lc0_name,
        lc0_args=lc0_args,
        opponents=opponents,
        pgn_path=pgn_path,
        openings_path=openings_path,
        openings_format=openings_format,
    )
    rc, interrupted = run_cutechess(cmd)
    if rc != 0 and not interrupted:
        print(f"WARNING: cutechess-cli exited with code {rc}; analyzing any completed games.", flush=True)

    parsed = parse_pgn_results(pgn_path, lc0_name, ref_elos)
    selected_ref_elos = {name: float(elo) for name, elo, _p, _pr, _ea in opponents}
    anchors_in_pgn = {
        name: selected_ref_elos[name]
        for name in parsed["players"]
        if name in selected_ref_elos and name != lc0_name
    }
    mle = compute_mle_elo(
        parsed["opponent_stats"],
        selected_ref_elos,
        bootstrap_sims=args.bootstrap_sims,
        seed=args.seed,
    )
    ordo = run_ordo(
        pgn_path=pgn_path,
        anchors=anchors_in_pgn,
        out_dir=out_dir,
        target_name=lc0_name,
        ordo_sims=args.ordo_sims,
    )
    config = {
        "mode": "tournament",
        "checkpoint": str(checkpoint),
        "uci_script": str(DEFAULT_UCI_SCRIPT),
        "engine_backend": args.engine,
        "device": args.device,
        "threads": args.threads,
        "batch": args.batch,
        "time_control": time_control_label,
        "timemargin_ms": args.timemargin,
        "tournament": args.tournament,
        "games_per_pair": args.games,
        "concurrency": args.concurrency,
        "opponents": [o[0] for o in opponents],
        "openings": str(openings_path) if openings_path else None,
        "maxmoves": args.maxmoves,
        "adjudicate": not args.no_adjudicate,
        "seed": args.seed,
        "cutechess_returncode": rc,
        "interrupted": interrupted,
    }
    paths = {
        "pgn": str(pgn_path),
        "openings": str(openings_path) if openings_path else None,
        "ordo_txt": ordo.get("ordo_txt"),
        "ordo_csv": ordo.get("ordo_csv"),
        "ordo_h2h": ordo.get("ordo_h2h"),
        "summary_json": str(json_path),
    }
    save_json_summary(json_path, config, parsed, mle, ordo, paths)
    print_report(config, parsed, mle, ordo, paths)
    return 130 if interrupted else rc


if __name__ == "__main__":
    raise SystemExit(main())
