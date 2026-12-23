## Challenge 6 - reward optimisation

Q-Learning, 2 seeds, 500 episodes (1000 on the loopy board). BFS: Board-30 = 4, Board-100 = 7, Board-30-loopy = 4. Shaping = potential-based with phi(s) = 2s. Naive bonus = +2 per square gained, nothing taken back after a snake. 'Settled' = first checkpoint after which the number of greedy moves never changes again.

| Board | Reward | Optimal policy for this reward | Agents that finish the game | Moves when finishing | Settled at episode |
|---|---|---|---|---|---|
| Board-30 | Brief's reward | finishes in 5 | 2/2 | 4.0 | 50 ± 0 |
| Board-30 | Step-only | finishes in 4 | 2/2 | 4.0 | 25 ± 0 |
| Board-30 | Brief + shaping | finishes in 5 | 2/2 | 4.5 | 25 ± 0 |
| Board-30 | Brief + naive bonus | **never finishes** | 2/2 | 4.0 | 25 ± 0 |
| Board-100 | Brief's reward | finishes in 7 | 2/2 | 7.0 | 25 ± 0 |
| Board-100 | Step-only | finishes in 7 | 2/2 | 7.0 | 112 ± 12 |
| Board-100 | Brief + shaping | finishes in 7 | 0/2 | - | 500 ± 0 |
| Board-100 | Brief + naive bonus | **never finishes** | 2/2 | 7.0 | 25 ± 0 |
| Board-30-loopy | Brief's reward | **never finishes** | 2/2 | 4.0 | 25 ± 0 |
| Board-30-loopy | Step-only | finishes in 4 | 2/2 | 4.0 | 25 ± 0 |
| Board-30-loopy | Brief + shaping | **never finishes** | 2/2 | 4.0 | 38 ± 12 |
| Board-30-loopy | Brief + naive bonus | **never finishes** | 2/2 | 4.0 | 50 ± 25 |

**What the exploit looks like** (greedy path of seed 0 on the loopy board, first 25 squares):

- Brief's reward: 1 → 8 → 23 → 29 → 30
- Step-only: 1 → 8 → 23 → 29 → 30
- Brief + shaping: 1 → 8 → 23 → 29 → 30
- Brief + naive bonus: 1 → 8 → 23 → 29 → 30
