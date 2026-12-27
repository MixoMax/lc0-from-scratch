# From Neural Network Outputs to Best Move: How an Lc0-Style Engine Thinks

If you abstract away the convolutional layers inside an Lc0-style chess neural network (like `ChessNet` / `ChessNetV2` in this repository), the network is just a single pure function:

```text
F(board_state [52 x 8 x 8])  --->  ( [w, d, l] logits,  [64 x 64] move logits )
```

A natural first question is: **if the network already scores every `(from_square, to_square)` move, why doesn't it just run `F(board)` once and play the legal move with the highest score? And where do the three Win/Draw/Loss numbers even fit in?**

This report traces how both outputs flow from raw floating-point numbers into the final move choice—explained using standard computer science concepts (trees, averages, priority scores, and recursion) rather than deep learning jargon.

---

## 1. The Short Answer: Intuition vs. Calculation

Think of the neural network `F` as a **Grandmaster's half-second glance** at a chessboard:
- The **Policy head** (`64 x 64` logits) is *move intuition*: "If I only had 0.5 seconds, which candidate moves immediately jump out at me?"
- The **Value head** (`[w, d, l]` logits) is *positional judgment*: "Who looks better right now—me or my opponent?"

If you only run `F(board)` **once** and pick the legal move with the highest policy score, you get a *pure-intuition* player. It plays surprisingly reasonable-looking chess, **but it cannot calculate**. A neural network has a fixed number of layers (fixed computation depth), so it cannot unroll a 6-move tactical forcing sequence or verify that a tempting capture walks into a back-rank checkmate two moves later.

To actually *calculate*, an Lc0-style engine wraps `F` inside a tree search algorithm called **Monte Carlo Tree Search (MCTS)** with **PUCT** (*Predictor + Upper Confidence Bound applied to Trees*).

If you have seen **Minimax** before, MCTS is a close cousin—with one major twist:
- **Minimax** explores the game tree broadly to a fixed depth (which explodes as roughly $35^d$ in chess).
- **MCTS** grows an **asymmetric, selective tree** one leaf at a time, spending almost all of its budget on the 2–4 lines that actually matter.

Here is the core division of labor between the two heads of `F`:

| Network Output | Role in Tree Search | Direction of Flow |
| :--- | :--- | :--- |
| **Policy head** (`64 x 64` logits) | Guides **which branches to explore first** (prior probabilities $P$) | **Going DOWN the tree** (Selection) |
| **Value head** (`[w, d, l]` logits) | Scores **how good a leaf position is** (scalar value $v \in [-1, +1]$) | **Going UP the tree** (Backpropagation) |

---

## 2. Step 0: Turning Raw Logits into Usable Numbers

Neural networks output **logits**: unbounded raw numbers from $-\infty$ to $+\infty$. A logit of `+3.0` is better than `+1.0`, which is better than `-2.5`, but they are not percentages yet.

To turn a list of logits $[z_1, z_2, \dots, z_k]$ into probabilities that are all positive and sum to `1.0` (100%), we apply **Softmax**:

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^{k} e^{z_j}}$$

Think of Softmax as a "smooth winner-take-most normalizer": exponentiating ($e^{z}$) makes every number positive and amplifies differences, and dividing by the sum turns them into clean probabilities.

### 2.1 Processing the Policy Output (`64 x 64` Logits -> Move Priors $P$)

1. **Extract geometrically possible moves**: A `64 x 64` matrix (`q^T @ k`) scores all 4,096 `(from, to)` square pairs. Most pairs (like `a1` to `b4`) can never be a chess move. In this repo (`encoding.py`, `network.py`), the model indexes out the **1,880** geometrically valid moves (queen-like rays, knight jumps, and 88 pawn promotions with extra promotion-piece offsets).
2. **Mask illegal moves**: In any given chess position, only ~20–40 moves are actually legal. We gather the logits *only* for the legal moves (and set any padded/illegal slots to $-\infty$, specifically `-1e9` in `network.py:legal_logits`).
3. **Apply Softmax**: Running Softmax over just the legal moves produces a **prior probability** $P(m)$ for every legal move $m$, where $\sum_m P(m) = 1.0$.

Example output for a position:
- `Nf3`: $P = 0.42$
- `d4`: $P = 0.31$
- `e4`: $P = 0.20$
- *(17 other legal moves sharing the remaining `0.07`)*

### 2.2 Processing the Value Output (`[w, d, l]` Logits -> Scalar Value $v$)

The input board is always oriented from the **current player-to-move's perspective** (the board is flipped vertically when it is Black's turn). So the three value logits $[z_W, z_D, z_L]$ always mean:
- $z_W$: likelihood that **the player to move** will win,
- $z_D$: likelihood of a draw,
- $z_L$: likelihood that **the player to move** will lose.

We convert them in two lines of math (see `evaluator.py` and `inference.py`):

1. **Softmax** to get three probabilities that sum to 1:
   $$(p_W, \; p_D, \; p_L) = \text{softmax}(z_W, \; z_D, \; z_L)$$
2. **Collapse to a single expected score $v \in [-1, +1]$**:
   $$v = (+1)\cdot p_W + (0)\cdot p_D + (-1)\cdot p_L = p_W - p_L$$

- $v = +1.0$: certain win for the side to move.
- $v = 0.0$: equal / drawn position.
- $v = -1.0$: certain loss for the side to move.

> **Wait—if we immediately collapse `[w, d, l]` into `p_W - p_L`, why predict 3 numbers instead of 1?**
>
> Two reasons:
> 1. **Cleaner learning**: Predicting a 3-class probability distribution (Win / Draw / Loss) with cross-entropy loss trains much more stably than trying to regress a single number between `-1` and `+1`.
> 2. **Richer information**: Notice that `(W=50%, D=0%, L=50%)` (a wild, double-edged tactical mess) and `(W=0%, D=100%, L=0%)` (a dead-drawn king-and-pawn endgame) both have $v = 0.0$. While this codebase uses $v = p_W - p_L$ directly during search, full production Lc0 can also use $p_D$ for **contempt** (slightly penalizing draws when playing a weaker opponent) and for showing W/D/L odds in chess GUIs.

---

## 3. The Data Structure: The MCTS Game Tree

In code (see `Node` in `search.py` and `MCTSNode`/`MCTSEdge` in `src/Engine/bb_search.f90`), the search maintains a tree where:
- Every **Node** represents a board state.
- Every **Edge** leaving a node represents one legal move $m$ from that board state, pointing to the child node reached after playing $m$.

Each edge stores **three numbers**:

| Field | Symbol | Type | Meaning |
| :--- | :---: | :--- | :--- |
| `prior` | $P$ | `float` | The policy head's initial probability for this move. Set once on expansion. |
| `n` | $N$ | `int` | **Visit count**: how many simulations have passed through this move so far (starts at `0`). |
| `w` | $W$ | `float` | **Total backed-up value**: the sum of all leaf evaluations returned through this move (starts at `0.0`). |

From $W$ and $N$, we compute the edge's **mean value**:

$$Q(m) = \frac{W(m)}{N(m)}$$

Think of $Q(m)$ as the **empirical track record** of move $m$: "Across the $N(m)$ future lines we actually checked after playing $m$, what was our average outcome?"

Each node also tracks:
- `total` ($N_{\text{parent}} = \sum_m N(m)$): total visits through this node so far.
- `v`: the neural network's own value estimate of this node when it was first expanded.

---

## 4. The MCTS Loop: How One Simulation Works

To pick a move, the engine starts with a root node (the current board) and runs a loop of **simulations** (e.g., 128, 400, or 10,000 iterations). Each simulation has **3 phases**:

```mermaid
flowchart LR
    A["1. SELECTION<br/>Walk down tree<br/>picking argmax PUCT<br/>(uses Q and Policy P)"] --> B["2. EXPANSION & EVAL<br/>Hit unexpanded leaf<br/>Run F(leaf) once<br/>Get Priors P & Value v"]
    B --> C["3. BACKPROPAGATION<br/>Walk back to root<br/>Flip sign each ply<br/>Update N and W (hence Q)"]
    C -.->|Repeat N times| A
```

### Phase 1: Selection (Walking Down the Tree via PUCT)

Starting at the root, as long as we are at an already-expanded node, we pick the child move $m$ that maximizes the **PUCT score**:

$$\text{Score}(m) = \underbrace{Q(m)}_{\substack{\text{Exploitation}\\\text{(from Value head)}}} \;+\; \underbrace{c_{\text{puct}} \cdot P(m) \cdot \frac{\sqrt{1 + N_{\text{parent}}}}{1 + N(m)}}_{\substack{\text{Exploration bonus}\\\text{(from Policy head)}}}$$

*(In `search.py`, the constant $c_{\text{puct}} = 1.5$.)*

Look at how cleanly those two halves balance each other:

1. **Exploitation — $Q(m)$**: Favors moves that have actually scored well in deeper simulations so far.
2. **Exploration — $c_{\text{puct}} \cdot P(m) \cdot \frac{\sqrt{1 + N_{\text{parent}}}}{1 + N(m)}$**:
   - Proportional to **$P(m)$**: moves the policy head liked get a big head start.
   - Divided by **$1 + N(m)$**: every time we visit move $m$, its exploration bonus shrinks!
   - Multiplied by **$\sqrt{1 + N_{\text{parent}}}$**: as we spend more total visits at this node, unvisited or lightly visited alternatives slowly creep back up so the engine never gets completely tunnel-visioned.

**What about unvisited moves ($N(m) = 0$)?**
You can't divide `W / 0`, so unvisited edges need a default $Q$ value, called **First Play Urgency (FPU)**. In `search.py`, unvisited moves default to:

$$Q_{\text{unvisited}} = v_{\text{parent}} - 0.2$$

That is, the engine assumes an untried move is slightly worse than the current position's value. This prevents wasting visits on low-prior moves unless the top candidate moves turn out worse than expected.

### Phase 2: Expansion & Neural Evaluation (Calling `F`)

Eventually, walking down the tree hits a **leaf**—a node whose children haven't been created yet.

1. **Check for game over first**: If the position is checkmate, the side to move has lost, so the exact value is `v = -1.0`. If it's stalemate, 3-fold repetition, 50-move rule, or insufficient material, `v = 0.0`. No neural network call needed!
2. **Otherwise, call the neural network `F(leaf)`**:
   - The **Policy head** (after legal masking + Softmax) fills in the `prior` ($P$) for every legal move out of this leaf, expanding the tree by one level.
   - The **WDL Value head** (after Softmax + $p_W - p_L$) produces the scalar evaluation `v` for this leaf.

### Phase 3: Backpropagation (Bubbling `v` Back Up with Sign Flips)

Now we walk **back up** the exact path of `(parent, edge)` pairs we took from the root to this leaf.

Because chess is a two-player zero-sum game, **the side to move flips at every ply (half-move)**:
- If the leaf position is good for Black ($v = +0.70$), then the move White just played to reach that leaf was *bad* for White ($-0.70$).
- One ply above that, it's good for Black again ($+0.70$), and so on.

So at each step walking back up to the root (`search.py:backup`):

```python
for parent, edge in reversed(path):
    value = -value          # flip perspective: opponent's gain is my loss
    parent.n[edge] += 1     # one more visit through this move
    parent.w[edge] += value # accumulate the score
    parent.total += 1
```

That's it! One simulation is complete. The tree now has one more expanded node, and every ancestor edge on the path has an updated visit count $N$ and average value $Q = W / N$.

---

## 5. A Concrete Mini-Walkthrough: Catching a Blunder

Suppose it's White's turn at the root. The network evaluates the root as roughly equal ($v_{\text{root}} = 0.0$, so unvisited moves start with FPU $Q = -0.20$), and the policy head gives three candidate moves:
- **Move A** (a flashy queen grab that actually walks into a tactic): $P = 0.60$
- **Move B** (a solid developing move): $P = 0.30$
- **Move C** (a quiet pawn move): $P = 0.10$

Watch what happens over the first few simulations (using $c_{\text{puct}} = 1.5$):

1. **Simulation 1**: All moves have $N = 0$, $Q_{\text{fpu}} = -0.20$, $N_{\text{parent}} = 0$.
   - Score(A) = $-0.20 + 1.5 \times 0.60 \times \frac{\sqrt{1}}{1} = +0.70$  **(picked!)**
   - Score(B) = $-0.20 + 1.5 \times 0.30 \times 1 = +0.25$
   - Score(C) = $-0.20 + 1.5 \times 0.10 \times 1 = -0.05$
   - We play **Move A** and call `F` on the resulting board (Black to move).
   - Black's value head spots the tactical refutation and says: **"Black is winning!"** $\to [p_W=0.92, p_D=0.06, p_L=0.02] \to v = +0.90$ (for Black).
   - **Backprop**: Flip sign for White $\to -0.90$. Now Move A has $N=1, W=-0.90, Q=-0.90$.

2. **Simulation 2**: Now $N_{\text{parent}} = 1$. Recompute PUCT scores at the root:
   - Score(A) = $-0.90 + 1.5 \times 0.60 \times \frac{\sqrt{2}}{1 + 1} = -0.90 + 0.64 = -0.26$
   - Score(B) = $-0.20 + 1.5 \times 0.30 \times \frac{\sqrt{2}}{1 + 0} = -0.20 + 0.64 = +0.44$  **(picked!)**
   - Score(C) = $-0.20 + 1.5 \times 0.10 \times \frac{\sqrt{2}}{1 + 0} = -0.20 + 0.21 = +0.01$
   - Even though Move A had **twice the policy prior**, its bad backed-up value ($Q = -0.90$) tanked its score, so MCTS immediately pivots to **Move B**!
   - We play **Move B**, call `F` on Black's reply position, and the value head says Black is slightly worse: $v = -0.25$ (for Black).
   - **Backprop**: Flip sign for White $\to +0.25$. Now Move B has $N=1, W=+0.25, Q=+0.25$.

3. **Simulations 3..400**:
   - Move B now has *both* a positive $Q$ and a decent prior, so it keeps getting explored deeper (3, 4, 5+ moves ahead).
   - Move A is almost abandoned because its $Q$ is terrible.
   - Move C gets checked a few times once $\sqrt{1 + N_{\text{parent}}}$ grows large enough, just in case it's a hidden gem.

Notice the magic: **a pure policy-only player would have blundered with Move A**. Combining the policy head (initial search priority) with the WDL value head (backed-up verification) caught the blunder in a single step!

---

## 6. Picking the Final Move at the End

Once the budget runs out (e.g., 400 simulations or the chess clock says stop), how does the engine choose the move to actually play on the board?

### During Competitive Play (`uci.py`)
It picks the root move with the **highest visit count $N$** (breaking ties by highest $W$/$Q$, then highest prior $P$; or immediately playing a proven forced checkmate if found):

$$\text{best\_move} = \arg\max_m \; N(m)$$

**Why most visits $N$ instead of highest average value $Q$?**
Suppose Move X was visited **340 times** and held up to deep scrutiny with $Q = +0.35$. Move Y was visited **1 time** and happened to get a slightly optimistic leaf evaluation of $Q = +0.40$ before deeper replies were checked. Picking the most-visited move is much more robust: PUCT *only* keeps pouring visits into a move if its $Q$ remains strong long after its initial policy bonus has decayed away.

For human-readable chess GUIs, `uci.py` also converts the chosen move's final $Q \in (-1, 1)$ into a familiar **centipawn score** (where `+100 cp` $\approx$ up one pawn):

$$\text{cp} = \text{round}\big(90 \cdot \tan(1.5637541897 \cdot Q)\big)$$

### During Self-Play Training (`search.py`)
When the engine is playing against itself to generate training data, always picking $\arg\max N$ would make it play the exact same games over and over. So during self-play:
1. **Dirichlet noise** is mixed into the root priors ($0.75 \cdot P + 0.25 \cdot \text{Dirichlet}(0.3)$) so the engine tries diverse lines.
2. For the **first 24 plies** (12 full moves), it **samples** a move randomly with probability proportional to its visit share $N(m) / N_{\text{total}}$.
3. After ply 24, it switches to greedy $\arg\max_m N(m)$ to play out the middlegame and endgame accurately.

### Closing the Loop: How Search Teaches the Network
In AlphaZero / Lc0 self-play, the search results become the training labels for the next version of `F`:
- **Policy head target**: the MCTS root visit distribution $\pi(m) = N(m) / N_{\text{total}}$ (a much smarter move distribution than the raw policy head started with!).
- **WDL Value head target**: the actual game outcome (Win / Draw / Loss, optionally blended with the searched root $Q$ value).

Over thousands of games, the network's half-second "intuition" absorbs what the tree search discovered by calculation—and better intuition lets the tree search calculate even deeper next time.

---

## 7. One Practical Twist: Batching & Virtual Loss

Evaluating a neural network on a GPU, TPU, or SIMD CPU is vastly faster when you feed it a **batch** of positions at once (e.g., 8 to 2,048 boards) instead of 1 board at a time.

That creates a subtle concurrency problem: if you walk down the same tree 8 times in a row to collect 8 leaves *before* calling `F`, the tree hasn't been updated yet—so naive PUCT would pick the **exact same leaf 8 times**!

The fix is **Virtual Loss** (see `Node.select` in `search.py` and `visit_batch` in `inference.py`):
- While a leaf is "in flight" waiting for the neural network batch, we temporarily pretend that visit was a **loss** (`n += in_flight`, `w -= in_flight`).
- That temporarily drags down that branch's $Q$ score, steering the next selection in the batch to explore a *different* promising branch.
- As soon as the batch returns from `F`, the temporary virtual loss is removed and replaced with the real backed-up value $v$.

---

## 8. Where This Lives in This Codebase

If you want to read the exact implementation of every step above:

| Concept | File | Key Function / Class |
| :--- | :--- | :--- |
| `[52 x 8 x 8]` board encoding & 1,880 legal action IDs | `encoding.py` | `encode()`, `action_table()`, `move_ids()` |
| Neural network `F` (`q^T @ k` policy head + 3-logit WDL head) | `network.py` | `ChessNet`, `ChessNetV2`, `legal_logits()` |
| Policy Softmax & WDL Softmax $\to v = p_W - p_L$ | `evaluator.py`, `inference.py` | `LocalTorchEvaluator.eval_batch()`, `Predictor.eval_packed_batch()` |
| MCTS tree node, PUCT formula, FPU (`v - 0.2`), Virtual Loss, Backup | `search.py` | `Node.expand()`, `Node.select()`, `Game.backup()` |
| Batched leaf collection & Virtual Loss (Python) | `inference.py` | `visit_batch()`, `_backup()` |
| High-speed compiled MCTS (Fortran) | `src/Engine/bb_search.f90`, `src/Engine/bb_uci_search.f90` | `MCTSNode`, `MCTSEdge`, `f_uci_collect_batch` |
| Final move selection (`argmax N`) & Q-to-centipawn conversion | `uci.py` | `simulations()`, `_q_to_cp()` |
