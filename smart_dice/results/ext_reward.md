## Challenge 6 - reward optimisation

Q-Learning, 10 seeds, 5000 episodes (20000 on the loopy board). BFS: Board-30 = 4, Board-100 = 7, Board-30-loopy = 4. Shaping = potential-based with phi(s) = 2s. Naive bonus = +2 per square gained, nothing taken back after a snake. 'Settled' = first checkpoint after which the number of greedy moves never changes again.

| Board | Reward | Optimal policy for this reward | Agents that finish the game | Moves when finishing | Settled at episode |
|---|---|---|---|---|---|
| Board-30 | Brief's reward | finishes in 5 | 10/10 | 5.0 | 428 ± 185 |
| Board-30 | Step-only | finishes in 4 | 10/10 | 4.0 | 48 ± 21 |
| Board-30 | Brief + shaping | finishes in 5 | 10/10 | 5.0 | 392 ± 129 |
| Board-30 | Brief + naive bonus | **never finishes** | 0/10 | - | 820 ± 201 |
| Board-100 | Brief's reward | finishes in 7 | 10/10 | 7.0 | 145 ± 252 |
| Board-100 | Step-only | finishes in 7 | 10/10 | 7.1 | 238 ± 246 |
| Board-100 | Brief + shaping | finishes in 7 | 10/10 | 7.0 | 1605 ± 33 |
| Board-100 | Brief + naive bonus | **never finishes** | 0/10 | - | 508 ± 50 |
| Board-30-loopy | Brief's reward | **never finishes** | 0/10 | - | 652 ± 79 |
| Board-30-loopy | Step-only | finishes in 4 | 10/10 | 4.0 | 45 ± 10 |
| Board-30-loopy | Brief + shaping | **never finishes** | 0/10 | - | 600 ± 34 |
| Board-30-loopy | Brief + naive bonus | **never finishes** | 0/10 | - | 555 ± 40 |

**What the exploit looks like** (greedy path of seed 0 on the loopy board, first 25 squares):

- Brief's reward: 1 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 ...
- Step-only: 1 → 8 → 23 → 28 → 30
- Brief + shaping: 1 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 ...
- Brief + naive bonus: 1 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 → 8 → 15 → 4 ...
