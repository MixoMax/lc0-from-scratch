"""Simple FastAPI server to play against uci.py in a web browser."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import chess
import chess.engine
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("chess_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

SERVER_DIR = Path(__file__).resolve().parent
REPO_ROOT = SERVER_DIR.parent
UCI_PATH = REPO_ROOT / "uci.py"
INDEX_PATH = SERVER_DIR / "index.html"

_checkpoint_override: Path | None = None
_engine: chess.engine.SimpleEngine | None = None
_engine_lock = threading.Lock()
_active_checkpoint: Path | None = None
_checkpoint_label: str = ""


def resolve_checkpoint() -> tuple[Path, str]:
    """Resolve the checkpoint path and a human-readable display label."""
    if _checkpoint_override is not None:
        path = _checkpoint_override
        if not path.is_absolute():
            path = (REPO_ROOT / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path, _display_label(path)

    env_ckpt = os.environ.get("CHECKPOINT")
    if env_ckpt:
        path = Path(env_ckpt)
        if not path.is_absolute():
            path = (REPO_ROOT / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint from CHECKPOINT env not found: {path}")
        return path, _display_label(path)

    primary = REPO_ROOT / "checkpoints" / "latest.pt"
    if primary.is_file():
        return primary, "checkpoints/latest.pt"

    fallback = REPO_ROOT / "latest.pt"
    if fallback.is_file():
        logger.warning(
            "checkpoints/latest.pt not found; falling back to %s", fallback
        )
        return fallback, "latest.pt (fallback; checkpoints/latest.pt not found)"

    raise FileNotFoundError(
        "No checkpoint found. Place a model at checkpoints/latest.pt (or latest.pt), "
        "or set the CHECKPOINT environment variable / --checkpoint flag."
    )


def _display_label(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _start_engine(checkpoint: Path) -> chess.engine.SimpleEngine:
    cmd = [sys.executable, str(UCI_PATH), str(checkpoint)]
    logger.info("Starting UCI engine: %s (cwd=%s)", " ".join(cmd), REPO_ROOT)
    engine = chess.engine.SimpleEngine.popen_uci(
        cmd,
        timeout=60.0,
        cwd=str(REPO_ROOT),
    )
    engine.ping()
    logger.info("UCI engine ready with checkpoint: %s", checkpoint)
    return engine


def _stop_engine() -> None:
    global _engine
    if _engine is not None:
        try:
            _engine.quit()
        except Exception:
            pass
        finally:
            _engine = None


def _ensure_engine() -> chess.engine.SimpleEngine:
    global _engine, _active_checkpoint, _checkpoint_label
    if _engine is None:
        ckpt, label = resolve_checkpoint()
        _active_checkpoint = ckpt
        _checkpoint_label = label
        _engine = _start_engine(ckpt)
    return _engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _engine, _active_checkpoint, _checkpoint_label
    ckpt, label = resolve_checkpoint()
    _active_checkpoint = ckpt
    _checkpoint_label = label
    with _engine_lock:
        _engine = _start_engine(ckpt)
    try:
        yield
    finally:
        with _engine_lock:
            _stop_engine()


app = FastAPI(title="lc0-from-scratch Chess Server", lifespan=lifespan)


class StateRequest(BaseModel):
    moves: list[str] = Field(default_factory=list)


class EngineMoveRequest(BaseModel):
    moves: list[str] = Field(default_factory=list)
    movetime_ms: int = Field(default=1000, ge=10, le=60000)
    game_id: str = Field(default="default", min_length=1, max_length=128)


def build_board(moves: list[str]) -> tuple[chess.Board, list[str], dict[str, str] | None]:
    board = chess.Board()
    san_moves: list[str] = []
    last_move: dict[str, str] | None = None
    for idx, uci in enumerate(moves):
        try:
            move = board.parse_uci(uci)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid or illegal move at index {idx} ({uci!r}): {exc}",
            ) from exc
        if move not in board.legal_moves:
            raise HTTPException(
                status_code=400,
                detail=f"Illegal move at index {idx}: {uci!r}",
            )
        san = board.san(move)
        board.push(move)
        san_moves.append(san)
        last_move = {
            "from": chess.square_name(move.from_square),
            "to": chess.square_name(move.to_square),
            "uci": move.uci(),
            "san": san,
        }
    return board, san_moves, last_move


def serialize_state(
    board: chess.Board,
    san_moves: list[str],
    last_move: dict[str, str] | None,
    checkpoint_label: str,
) -> dict[str, Any]:
    outcome_obj = board.outcome(claim_draw=True)
    game_over = outcome_obj is not None

    legal_moves: dict[str, list[dict[str, Any]]] = {}
    if not game_over:
        for mv in board.legal_moves:
            from_sq = chess.square_name(mv.from_square)
            legal_moves.setdefault(from_sq, []).append(
                {
                    "to": chess.square_name(mv.to_square),
                    "uci": mv.uci(),
                    "promotion": chess.piece_symbol(mv.promotion) if mv.promotion else None,
                    "capture": board.is_capture(mv),
                    "san": board.san(mv),
                }
            )

    in_check = board.is_check()
    king_sq = board.king(board.turn) if in_check else None

    outcome = None
    if outcome_obj is not None:
        if outcome_obj.winner is True:
            winner = "white"
        elif outcome_obj.winner is False:
            winner = "black"
        else:
            winner = None
        outcome = {
            "result": outcome_obj.result(),
            "termination": outcome_obj.termination.name.lower().replace("_", " "),
            "winner": winner,
        }

    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "moves": [m.uci() for m in board.move_stack],
        "san_moves": san_moves,
        "legal_moves": legal_moves,
        "last_move": last_move,
        "in_check": in_check,
        "king_square": chess.square_name(king_sq) if king_sq is not None else None,
        "game_over": game_over,
        "outcome": outcome,
        "checkpoint": checkpoint_label,
    }


def serialize_info(board_before_move: chess.Board, info: chess.engine.InfoDict) -> dict[str, Any]:
    depth = info.get("depth")
    nodes = info.get("nodes")
    nps = info.get("nps")
    raw_time = info.get("time")
    time_ms = round(raw_time * 1000) if raw_time is not None else None

    score_cp: int | None = None
    score_mate: int | None = None
    score_text: str | None = None
    raw_score = info.get("score")
    if raw_score is not None:
        white_score = raw_score.white()
        if white_score.is_mate():
            mate_val = white_score.mate()
            if mate_val is not None:
                score_mate = mate_val
                sign = "+" if mate_val > 0 else "-"
                score_text = f"{sign}M{abs(mate_val)}"
        else:
            cp_val = white_score.score()
            if cp_val is not None:
                score_cp = cp_val
                score_text = f"{cp_val / 100.0:+.2f}"

    pv_uci: list[str] = []
    pv_san: list[str] = []
    raw_pv = info.get("pv")
    if raw_pv:
        pv_board = board_before_move.copy(stack=False)
        for mv in raw_pv:
            if mv not in pv_board.legal_moves:
                break
            try:
                pv_san.append(pv_board.san(mv))
                pv_uci.append(mv.uci())
                pv_board.push(mv)
            except ValueError:
                break

    candidates: list[dict[str, Any]] = []
    raw_string_out: str | None = None
    info_str = info.get("string")
    if isinstance(info_str, str):
        parsed_moves_json: str | None = None
        if info_str.startswith("moves "):
            parsed_moves_json = info_str[len("moves ") :]
        else:
            for line in info_str.splitlines():
                if line.startswith("moves "):
                    parsed_moves_json = line[len("moves ") :]
                    break
        if parsed_moves_json is not None:
            try:
                payload = json.loads(parsed_moves_json)
                raw_moves = payload.get("moves", []) if isinstance(payload, dict) else []
                for entry in raw_moves[:8]:
                    uci = entry.get("uci")
                    if not isinstance(uci, str):
                        continue
                    try:
                        mv = chess.Move.from_uci(uci)
                        san = board_before_move.san(mv) if mv in board_before_move.legal_moves else uci
                    except ValueError:
                        san = uci
                    candidates.append(
                        {
                            "uci": uci,
                            "san": san,
                            "n": entry.get("n"),
                            "p": entry.get("p"),
                            "prior": entry.get("prior"),
                            "q": entry.get("q"),
                        }
                    )
            except json.JSONDecodeError:
                raw_string_out = info_str[:240]
        else:
            raw_string_out = info_str[:240]

    return {
        "depth": depth,
        "nodes": nodes,
        "nps": nps,
        "time_ms": time_ms,
        "score_cp": score_cp,
        "score_mate": score_mate,
        "score_text": score_text,
        "pv_uci": pv_uci,
        "pv_san": pv_san,
        "candidates": candidates,
        "raw_string": raw_string_out,
    }


@app.get("/")
def index() -> FileResponse:
    if not INDEX_PATH.is_file():
        raise HTTPException(status_code=404, detail="server/index.html not found")
    return FileResponse(INDEX_PATH, headers={"Cache-Control": "no-store"})


@app.post("/api/state")
def api_state(body: StateRequest) -> dict[str, Any]:
    board, san_moves, last_move = build_board(body.moves)
    return serialize_state(board, san_moves, last_move, _checkpoint_label)


@app.post("/api/engine-move")
def api_engine_move(body: EngineMoveRequest) -> dict[str, Any]:
    board, san_moves, _last_move = build_board(body.moves)
    if board.outcome(claim_draw=True) is not None:
        raise HTTPException(status_code=400, detail="Game is already over")

    limit = chess.engine.Limit(time=body.movetime_ms / 1000.0)
    with _engine_lock:
        engine = _ensure_engine()
        try:
            result = engine.play(
                board,
                limit,
                game=body.game_id,
                info=chess.engine.INFO_ALL,
            )
        except chess.engine.EngineTerminatedError:
            logger.warning("UCI engine terminated unexpectedly; restarting once and retrying")
            _stop_engine()
            engine = _ensure_engine()
            result = engine.play(
                board,
                limit,
                game=body.game_id,
                info=chess.engine.INFO_ALL,
            )

    if result.move is None:
        raise HTTPException(status_code=500, detail="Engine returned no move")

    # Serialize info BEFORE pushing result.move so PV and candidates match pre-move board.
    info_dict = serialize_info(board, result.info)

    san = board.san(result.move)
    board.push(result.move)
    san_moves.append(san)
    new_last_move = {
        "from": chess.square_name(result.move.from_square),
        "to": chess.square_name(result.move.to_square),
        "uci": result.move.uci(),
        "san": san,
    }

    return {
        "move": result.move.uci(),
        "san": san,
        "state": serialize_state(board, san_moves, new_last_move, _checkpoint_label),
        "info": info_dict,
    }


def main() -> None:
    global _checkpoint_override
    parser = argparse.ArgumentParser(description="FastAPI chess web server backed by uci.py")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional path to model checkpoint (defaults to checkpoints/latest.pt)",
    )
    args = parser.parse_args()
    _checkpoint_override = args.checkpoint
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
