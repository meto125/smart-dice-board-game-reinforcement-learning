# Smart Dice Board Game – RL Course Project

Pure Python + NumPy + Matplotlib (PyTorch only for `dqn.py`).

```
dicerl/
  boards.py     Board class, validated random generator, the 3 fixed boards, the "loopy" board
  env.py        DiceBoardEnv + apply_dice() (the transition function), reward table
  agents.py     Q-Learning, SARSA, Expected SARSA (tabular, epsilon-greedy)
  train.py      training loop, greedy evaluation, convergence criterion
  planning.py   BFS shortest path, value iteration (true optimum), exact policy evaluation, random-dice Markov chain
  plots.py      plotting helpers
  console.py    aligned tables in the terminal
experiments/
  core.py         required experiments: 3 boards x 3 algorithms x 10 seeds -> table + plots (~30 s)
  demo.py         demonstration: board -> random play -> learning -> trained play
  extensions.py   Challenges 1, 2, 3, 6  (stochastic | shield | dynamic | reward | all)
  multiplayer.py  Challenge 4
  dqn.py          Challenge 5 (needs `pip install torch`)
```

Run from the project root: `python experiments/core.py`, `python experiments/demo.py 100 SARSA`,
`python experiments/extensions.py reward`. Add `--quick` to any extension script for a fast smoke run.
`extensions.py` uses up to 8 CPU cores and shows a progress bar; it writes `results/ext_*.md`, `results/ext_*.json`
and `figures/ext_*.png`. Quick runs get the suffix `_quick`, so they never overwrite the full results.
`python dicerl/console.py` prints all saved result tables again without re-running anything.

---

## 1. MDP formulation (the logic)

| | |
|---|---|
| State | current square `s ∈ {1..N}` (Challenge 2: `(square, shield_left)`) |
| Action | dice value `a ∈ {1..6}` (index 0..5 in code) |
| Transition | `target = s + a`; if `target > N` → **invalid: stay on s, reward −10, game continues**; else apply ladder/snake at `target` (one jump, never chained) |
| Reward | goal +100 (replaces the others), ladder +20, normal −1, snake −20, invalid −10 |
| Terminal | reaching N. A step limit of 4N ends the episode as *truncated* (not terminal, so no bootstrapping cut) |
| γ | 0.99 |

**Markov property:** the next state and reward depend only on the current square and chosen dice, not on the
history → it's an MDP. In the core version it's even deterministic.

**Board generator rules** (`boards.is_valid`): no jump starts on 1 or N; every snake/ladder endpoint is a
distinct square (no chains, no square that is both); the goal is reachable; and **the reward-optimal
policy must actually finish the game** (`planning.reward_exploitable`).

The last rule matters. Under the brief's reward, a board can contain a cycle such as
ladder 5→8, ladder 9→15, snake 17→4, which is worth +20 + 20 − 20 = +20 per 3-move lap. The true optimal policy
then farms the cycle forever. Such boards are rejected for the core experiments.
`loopy_board()` keeps one on purpose for Challenge 6.

## 2. Algorithms

All three share the Q-table, the ε-greedy policy (random tie-breaking) and the hyperparameters:
α = 0.1, γ = 0.99, and ε decaying exponentially from 1.0 to 0.01 over 80% of training. Q starts at 0.

| | TD target | |
|---|---|---|
| Q-Learning | r + γ maxₐ' Q(s',a') | off-policy: learns the greedy optimum while exploring |
| SARSA | r + γ Q(s',a'), a' from ε-greedy | on-policy: learns the value of the exploring policy itself |
| Expected SARSA | r + γ Σ π(a'\|s') Q(s',a') | on-policy, lower variance (no sampling of a') |

**Baselines (`planning.py`, not used by the agents):**
- **BFS:** fewest rolls.
- **Value iteration:** the true reward-optimal policy, used to judge whether an agent learned *the* optimum.
- **`soft_value_iteration(ε)`:** the best policy *for an agent that keeps exploring with ε*. This is
  what SARSA targets.

**Convergence criterion (`train.convergence_episode`):** the greedy policy is evaluated every 25
episodes. "Converged" is the first checkpoint after which the greedy policy's success rate and return
never change again until the end of training.

## 3. Results from the core run (10 seeds)

| Board | Agent | Greedy moves | Greedy return | Converged at (mean ± sd) | Reached true optimum |
|---|---|---|---|---|---|
| 30 | Q-Learning | 5.0 | 138 | 525 ± 131 | 10/10 |
| 30 | SARSA | 4.0 | 118 | 80 ± 46 | 0/10 |
| 30 | Expected SARSA | 4.0 | 118 | 68 ± 48 | 0/10 |
| 50 | Q-Learning | 4.0 | 139 | 245 ± 383 | 10/10 |
| 50 | SARSA | 4.0 | 139 | 180 ± 271 | 10/10 |
| 50 | Expected SARSA | 4.0 | 139 | 85 ± 62 | 10/10 |
| 100 | Q-Learning | 7.0 | 178 | 145 ± 252 | 10/10 |
| 100 | SARSA | 7.0 | 178 | 360 ± 642 | 10/10 |
| 100 | Expected SARSA | 7.0 | 178 | 28 ± 8 | 10/10 |

Random policy: 12.1 / 21.0 / 41.9 moves on the 30 / 50 / 100 boards. BFS: 4 / 4 / 7 rolls.
Success is 100% for every agent, *including random*. With chosen dice and a 4N step limit, even random
play finishes. Moves and return are the informative metrics, and the report should say so.

**Findings worth writing up:**

1. **RL optimum ≠ BFS (Q10).** On Board-30 the reward-optimal path is 1→7→(9 ladder)13→18→(21 ladder)29→30.
   That is 5 moves, return 138, versus BFS's 4 moves and return 118. The +20 ladder reward buys an extra
   move. Changing the reward to step-only (Challenge 6) makes the RL optimum equal BFS.
2. **Q-Learning vs SARSA (Q5, Q6).** On Board-30, SARSA and Expected SARSA settle on the 4-move path on
   every seed; Q-Learning finds the 5-move optimum. The optimal path lands on 13, right before the snakes
   on 14 and 15. `soft_value_iteration` shows the 4-move path really is better for an agent exploring
   with ε ≳ 0.6 (the switch happens between 0.5 and 0.7). SARSA forms its estimates while ε is high.
   With Q starting at 0 (pessimistic, since true values are around +120) it seldom revisits the risky
   route. With 10,000 episodes SARSA also reaches 138 on 5/5 seeds. This is the cliff-walking effect.
3. **Board size (Q9).** Larger boards need more episodes for the early random phase: about 42 moves per
   episode at N = 100. Once Q-values propagate back from the goal, convergence is fast. The state space
   only grows linearly in N.

## 4. Extensions – what each one does and what it shows

Challenges 1–3 are scored by *exact* policy evaluation or by one greedy game per board, not by noisy training
returns (`planning.policy_performance`, checked against 360,000 simulated games). Full tables: `results/ext_*.md`.

### Challenge 1 / Env B – random dice (`extensions.py stochastic`)
- **Slippery dice:** the agent chooses a value, but with probability p a fair roll replaces it. The agent still
  has decisions, so Q-Learning and SARSA are compared with the value-iteration optimum. On Board-100 the learned
  policies need about 7 moves at p = 0, 13 at p = 0.5, 21 at p = 0.75 and 43 at p = 1. They stay close to the optimum up to
  p = 0.5 (return 154 vs 155) and fall behind at p = 0.75 (115–117 vs 125): noisier samples are harder to learn from.
- **Fully random dice (p = 1):** **the agent has no decision.** Every policy scores the same as random play. The MDP
  collapses to a Markov chain, so learning becomes *prediction*: TD(0) estimates the expected number of rolls and is
  checked against the exact linear solve. Estimate vs exact: 12.4 vs 12.4 (Board-30); 21.1 vs 21.1 (Board-50); 42.6 vs 43.0 (Board-100).
  The chance of winning within N rolls is 98.5 / 97.2 / 95.9% on the 30 / 50 / 100 boards.

![Challenge 1](figures/ext_stochastic.png)

### Challenge 2 – one snake shield (`shield`)
The state is `(square, shield_left)`. The shield is used automatically on the first snake hit. Slippery dice
(p = 0.3) are needed: with chosen dice a trained agent never lands on a snake.
- The shield cuts snake slides per game on every board (Board-100: 0.45 → 0.14).
- Knowing whether the shield is left changes the best action on 5 of 29, 13 of 49 and 17 of 99 squares.
- **It is worth little here.** Even perfect play gains only 0.6–1.9 points of return from that knowledge, and
  the learned agents did not beat the agent that cannot see its shield (differences are within the spread over
  seeds). Doubling the state space also halves the data per state.

![Challenge 2](figures/ext_shield.png)

### Challenge 3 / Env C – dynamic board (`dynamic`)
A new Board-30 layout every episode, tested on 300 layouts never seen in training, with no further learning.

| Agent | Moves | Win % |
|---|---|---|
| Random policy | 14.0 | 100 |
| Position only, trained on one fixed board | 23.4 | 86 |
| Position only, trained on changing boards | 41.0 | 70 |
| Sees what is on the next 6 squares, changing boards | 6.6 | 99 |
| Re-plan with BFS on every board | 3.6 | 100 |

- **Position-only agents do worse than random.** Their state cannot tell boards apart, and a deterministic policy
  that meets an unseen snake repeats the same mistake until the step limit.
- **The state representation fixes it.** With the next 6 squares as the state (4^6 = 4096 states with the same meaning on every
  board) the same algorithm generalises.
- **BFS is still better when the map is known**, because it sees the whole board.
- **Adaptation:** if the board changes once and learning goes on, the old Q-table needs about 100 episodes to win every
  game again. A new agent starting from zero is faster: the old, now wrong values must first be unlearned.

![Challenge 3](figures/ext_dynamic.png)

### Challenge 4 – two players (`multiplayer.py`)
Slippery dice and a bump rule (landing on the opponent sends them to 1). The state is `(my square, opponent square)`.
Win rate against a greedy rule-based opponent (one training seed, 5000 games): random 6%, the same greedy rule 50%,
Q-Learning 66%, SARSA 68%.

### Challenge 5 – DQN (`dqn.py`)
Replay buffer, target network and Huber loss, compared with tabular Q-Learning (3000 episodes, one seed). Moves to finish:

| Board | BFS | Tabular Q-Learning | DQN |
|---|---|---|---|
| 100 | 8 | 8 | 8 |
| 200 | 10 | 12 | 11 |
| 400 | 11 | 22 | 15 |

DQN is better on the larger boards but takes 1–2 minutes instead of 1 second. `--quick` is too short for the
400 board: DQN does not finish the game there.

### Challenge 6 – reward design (`reward`)
Four rewards on Board-30, Board-100 and the loopy board, 10 seeds each:

| Reward | Board-30 | Board-100 | Loopy board |
|---|---|---|---|
| Brief's reward | finishes, 5 moves | finishes, 7 moves | **never finishes (0/10)** |
| Step-only (−1 per move) | finishes, 4 moves = BFS | finishes, 7.1 moves (BFS = 7) | finishes, 4 moves = BFS |
| Brief + potential-based shaping, Φ(s) = 2s | finishes, 5 moves | finishes, 7 moves | **never finishes (0/10)** |
| Brief + naive bonus (+2 per square gained) | **never finishes (0/10)** | **never finishes (0/10)** | **never finishes (0/10)** |

- **Reward hacking:** on the loopy board none of the 10 agents finishes. Seed 0, for example, repeats 8 → 15 → 4 → 8 → … forever.
  This is the true optimum of the brief's reward, not a learning failure. Step-only removes the exploit.
- **Shaping keeps the optimal policy** (Ng et al., 1999; needs Φ(goal) = 0), including a bad one: it does not repair
  the loopy board. The naive bonus looks similar but takes nothing back after a snake, so it creates new loops.
- **Shaping did not speed up learning here.** Board-30 settled at about the same episode (392 vs 428) and Board-100 was much
  slower (1605 vs 145). Shaping acts like starting the Q-table at Φ(s), which is up to 198 on Board-100 while the
  true value near the goal is only about 100, so the agent first has to unlearn that optimism.

![Challenge 6](figures/ext_reward.png)

## 5. Research question: why RL if BFS exists?

On a known, deterministic, fixed board, BFS (or value iteration) is exact, instant and simpler, so use
it. RL earns its place when:
- the model is unknown and the agent only gets samples;
- transitions are stochastic, so "shortest path" stops being well defined and expected return or win
  probability is the target;
- the objective isn't path length (ladder bonuses, shields, an opponent);
- there are too many states to enumerate.

Even then, the dynamic-board result shows RL needs the right state representation to generalise.
