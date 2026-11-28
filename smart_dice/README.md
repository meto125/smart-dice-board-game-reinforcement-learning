# Smart Dice Board Game – RL Course Project

Pure Python + NumPy + Matplotlib (PyTorch only for `dqn.py`).

```
dicerl/
  boards.py     Board class, validated random generator, the 3 fixed boards, the "loopy" board
  env.py        DiceBoardEnv + apply_dice() (the transition function), reward table
  agents.py     Q-Learning, SARSA, Expected SARSA (tabular, epsilon-greedy)
  train.py      training loop, greedy evaluation, convergence criterion
  planning.py   BFS shortest path, value iteration (true optimum), random-dice Markov chain
  plots.py      plotting helpers
experiments/
  core.py         required experiments: 3 boards x 3 algorithms x 10 seeds -> table + plots (~30 s)
  demo.py         demonstration: board -> random play -> learning -> trained play
  extensions.py   Challenges 1, 2, 3, 6  (stochastic | shield | dynamic | reward | all)
  multiplayer.py  Challenge 4
  dqn.py          Challenge 5 (needs `pip install torch`, not tested here)
```

Run from the project root: `python experiments/core.py`, `python experiments/demo.py 100 SARSA`,
`python experiments/extensions.py reward`. Add `--quick` to any extension script for a fast smoke run.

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
ladder 5→8, ladder 9→15, snake 17→4, which is worth +20 − 3 moves per lap. The true optimal policy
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

## 4. Extensions – what each one does

- **Challenge 1 / Env B (`extensions.py stochastic`).**
  - *Slippery dice:* the agent chooses a value, but with probability p a fair roll replaces it. The agent
    still has decisions, and VI gives the expected-return optimum to compare against.
  - *Pure random dice:* **the agent has no decision**. The MDP collapses to a Markov chain, so learning
    becomes *prediction*. TD(0) estimates the expected number of rolls and is checked against the exact
    linear solve (`expected_rolls_random_dice`).
- **Challenge 2 (`shield`).** The state is `(square, shield_left)`. The shield is used automatically on
  the first snake hit. It only matters with slippery dice, since with chosen dice the agent never hits a
  snake. The script also counts the squares where the optimal action depends on the shield (17 of 99 on
  Board-100 with p = 0.3).
- **Challenge 3 / Env C (`dynamic`).** A new board every episode. A position-only Q-table cannot tell
  boards apart, so it learns an "average board" policy. In the quick run it did worse than random on
  unseen boards: a deterministic greedy policy can repeatedly land on a snake it can't see. This is the
  key argument for *observing the board* (function approximation, see `dqn.py`'s action-displacement
  features), and for re-planning with BFS when the map is known.
- **Challenge 4 (`multiplayer.py`).** Two players, slippery dice, and a bump rule (landing on the
  opponent sends them to 1). The state is `(my square, opponent square)`. Opponents tested: a greedy
  rule-based player and a random player.
- **Challenge 5 (`dqn.py`).** DQN with replay buffer, target network and Huber loss, compared with tabular
  Q-Learning on N = 100, 200 and 400. Needs torch. I couldn't run it here, so test it with `--quick` first.
- **Challenge 6 (`reward`).** Compares the brief's reward, a step-only reward (optimum = BFS), and
  potential-based shaping Φ(s) = 2s. Potential-based shaping provably keeps the optimal policy (Ng et
  al., 1999). It is run on a normal board and on the loopy board. To show the agent actually *learning*
  the exploit under the brief's reward, run it with the full 20k episodes. The quick run was too short.

## 5. Research question: why RL if BFS exists?

On a known, deterministic, fixed board, BFS (or value iteration) is exact, instant and simpler, so use
it. RL earns its place when:
- the model is unknown and the agent only gets samples;
- transitions are stochastic, so "shortest path" stops being well defined and expected return or win
  probability is the target;
- the objective isn't path length (ladder bonuses, shields, an opponent);
- there are too many states to enumerate.

Even then, the dynamic-board result shows RL needs the right state representation to generalise.

*Note:* the extension numbers above come from `--quick` smoke runs. Re-run the full versions before
reporting them.
