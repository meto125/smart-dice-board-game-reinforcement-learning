## Challenge 1 - random dice

**Slippery dice.** The agent still chooses a value, but with probability p a fair roll replaces it. Exact performance of the learned greedy policy, mean of 2 seeds, 1000 training episodes. Optimal = value iteration.

| Board | p | Moves: random policy | Moves: Q-Learning | Moves: SARSA | Moves: optimal | Return: Q-Learning | Return: SARSA | Return: optimal | Win %: Q-Learning | Win %: SARSA |
|---|---|---|---|---|---|---|---|---|---|---|
| Board-30 | 0.0 | 12.4 | 4.5 | 4.5 | 5.0 | 128 | 128 | 138 | 100.0 | 100.0 |
| Board-30 | 0.25 | 12.4 | 4.8 | 5.2 | 5.9 | 116 | 123 | 131 | 100.0 | 100.0 |
| Board-30 | 0.5 | 12.4 | 6.4 | 5.8 | 6.9 | 111 | 112 | 119 | 100.0 | 100.0 |
| Board-30 | 0.75 | 12.4 | 8.3 | 8.2 | 7.5 | 91 | 96 | 100 | 100.0 | 100.0 |
| Board-30 | 1.0 | 12.4 | 12.4 | 12.4 | 12.4 | 54 | 54 | 54 | 100.0 | 100.0 |
| Board-50 | 0.0 | 21.1 | 4.0 | 4.0 | 4.0 | 139 | 139 | 139 | 100.0 | 100.0 |
| Board-50 | 0.25 | 21.1 | 5.4 | 5.4 | 5.3 | 132 | 132 | 134 | 100.0 | 100.0 |
| Board-50 | 0.5 | 21.1 | 8.4 | 7.4 | 8.4 | 121 | 123 | 126 | 100.0 | 100.0 |
| Board-50 | 0.75 | 21.1 | 12.9 | 11.3 | 10.9 | 97 | 103 | 106 | 100.0 | 100.0 |
| Board-50 | 1.0 | 21.1 | 21.1 | 21.1 | 21.1 | 45 | 45 | 45 | 100.0 | 100.0 |
| Board-100 | 0.0 | 43.0 | 7.0 | 7.0 | 7.0 | 178 | 178 | 178 | 100.0 | 100.0 |
| Board-100 | 0.25 | 43.0 | 9.2 | 9.0 | 9.6 | 168 | 169 | 172 | 100.0 | 100.0 |
| Board-100 | 0.5 | 43.0 | 12.7 | 12.8 | 12.2 | 151 | 152 | 155 | 100.0 | 100.0 |
| Board-100 | 0.75 | 43.0 | 22.0 | 22.9 | 19.1 | 106 | 109 | 125 | 100.0 | 100.0 |
| Board-100 | 1.0 | 43.0 | 43.0 | 43.0 | 43.0 | 21 | 21 | 21 | 100.0 | 100.0 |

**Fully random dice.** The agent has no decision, so the MDP becomes a Markov chain and learning becomes prediction. TD(0) learns the expected game length from samples; the exact value comes from a linear solve.

| Board | Expected rolls (exact) | Expected rolls (TD(0)) | P(win within N/2 rolls) | P(win within N rolls) | P(win within 4N rolls) |
|---|---|---|---|---|---|
| Board-30 | 12.41 | 12.24 ± 0.10 | 76.6% | 98.5% | 100.0% |
| Board-50 | 21.06 | 19.89 ± 0.07 | 72.5% | 97.2% | 100.0% |
| Board-100 | 43.02 | 34.08 ± 0.11 | 71.4% | 95.9% | 100.0% |
