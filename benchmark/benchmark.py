from collections import Counter
from itertools import cycle
from multiprocessing.pool import ThreadPool

import pandas as pd
from chess import Board, Move
from chess.engine import SimpleEngine, Limit
import sys

# TODO: CHANGE THESE PARAMETERS
# NOTICE: ENGINE_COMMAND follows syntax shown in https://docs.python.org/3/library/subprocess.html#subprocess.Popen

X_THREADS = 4
X_VISITS = 320
X_BATCH = 1

CHECKPOINT = sys.argv[1]
ENGINE_COMMAND = ["python3", "../uci.py", CHECKPOINT, "--x-threads", str(X_THREADS), "--x-visits", str(X_VISITS), "--x-batch", str(X_BATCH)]
TIME_PER_MOVE_IN_SECONDS = 1
NUMBER_OF_THREADS = 6
BENCHMARK_FILE = "./student_benchmark_1000_2000_3000_each_20.csv"

print(f"{NUMBER_OF_THREADS=}, {X_THREADS=}, {X_VISITS=}, {X_BATCH=}")

# DONT TOUCH ANYTHING BELOW

def run_puzzle(puzzle):
    board = Board(puzzle["FEN"])
    moves = puzzle["Moves"].split(" ")
    played_moves = []
    for (player, solution_move) in zip(cycle(["PUZZLE", "ENGINE"]), moves):
        if player == "ENGINE":
            engine = SimpleEngine.popen_uci(ENGINE_COMMAND, timeout=200)
            result = engine.play(board, Limit(time=TIME_PER_MOVE_IN_SECONDS))
            engine.quit()
            engine_move = result.move
            engine_move_str = engine_move.uci()
            played_moves.append(engine_move_str)
            if engine_move_str != solution_move:
                puzzle["PlayedMoves"] = " ".join(played_moves)
                puzzle["Failed"] = True
                return 0
            board.push(engine_move)
        else:
            puzzle_move = Move.from_uci(solution_move)
            board.push(puzzle_move)
            played_moves.append(solution_move)
    puzzle["PlayedMoves"] = " ".join(played_moves)
    puzzle["Failed"] = False
    return 1


if __name__ == '__main__':
    puzzle_df = pd.read_csv(BENCHMARK_FILE)
    puzzle_df["Failed"] = False
    puzzle_df["PlayedMoves"] = ""
    score = 0
    puzzles = [puzzle for (_, puzzle) in list(puzzle_df.iterrows())]
    with ThreadPool(NUMBER_OF_THREADS) as pool:
        results = pool.imap_unordered(run_puzzle, puzzles)
        try:
            from tqdm import tqdm
            score = sum(tqdm(results, total=len(puzzles), desc="Benchmark", unit="puzzle"))
        except ImportError:
            score = sum(results)
    print(f"SCORE: {score}/{len(puzzle_df)}\n")

    failed_puzzles = [puzzle for puzzle in puzzles if puzzle["Failed"]]
    failed_categories_str = " ".join([puzzle["Themes"] for puzzle in failed_puzzles]).strip()
    if len(failed_puzzles) > 0:
        counted_failed_categories = Counter(failed_categories_str.split(" "))
        print("Failed Categories:")
        print("------------------")
        for (category, count) in counted_failed_categories.items():
            print(f"{category}: {count}")
        print("")
        print("Failed Puzzles")
        print("--------------")
        print("ID (Rating) - Expected Moves - Played Moves - Categories - Link")
        for puzzle in failed_puzzles:
            print(f"{puzzle['PuzzleId']}({puzzle['Rating']}) - {puzzle['Moves']} - {puzzle['PlayedMoves']} - {puzzle['Themes']} - https://lichess.org/training/f{puzzle['PuzzleId']}")