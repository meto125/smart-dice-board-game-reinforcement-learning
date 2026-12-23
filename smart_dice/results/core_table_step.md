| Board | Agent | Greedy moves | Success % | Greedy return | Episodes to converge (mean ± sd, n) | Reward-optimal seeds | Train moves (last 10%) | Train success % (last 10%) |
|---|---|---|---|---|---|---|---|---|
| Board-30 | Random policy | 12.07 | 100 | 52.7 | — | — | — | — |
| Board-30 | Q-Learning | 4.00 | 100 | 97.0 | 35 ± 12 (10/10) | 10/10 | 4.02 | 100 |
| Board-30 | SARSA | 4.00 | 100 | 97.0 | 88 ± 12 (10/10) | 10/10 | 4.02 | 100 |
| Board-30 | Expected SARSA | 4.00 | 100 | 97.0 | 88 ± 17 (10/10) | 10/10 | 4.02 | 100 |
| Board-50 | Random policy | 20.97 | 100 | 47.3 | — | — | — | — |
| Board-50 | Q-Learning | 4.00 | 100 | 97.0 | 108 ± 149 (10/10) | 10/10 | 4.04 | 100 |
| Board-50 | SARSA | 4.00 | 100 | 97.0 | 158 ± 35 (10/10) | 10/10 | 4.05 | 100 |
| Board-50 | Expected SARSA | 4.00 | 100 | 97.0 | 115 ± 17 (10/10) | 10/10 | 4.05 | 100 |
| Board-100 | Random policy | 41.88 | 100 | 26.4 | — | — | — | — |
| Board-100 | Q-Learning | 7.10 | 100 | 93.9 | 238 ± 246 (10/10) | 9/10 | 7.17 | 100 |
| Board-100 | SARSA | 7.00 | 100 | 94.0 | 865 ± 1154 (10/10) | 10/10 | 7.07 | 100 |
| Board-100 | Expected SARSA | 7.10 | 100 | 93.9 | 492 ± 57 (10/10) | 9/10 | 7.17 | 100 |

- **Board-30**: BFS shortest = 4 rolls; reward-optimal policy = 4 moves, return 97
- **Board-50**: BFS shortest = 4 rolls; reward-optimal policy = 4 moves, return 97
- **Board-100**: BFS shortest = 7 rolls; reward-optimal policy = 7 moves, return 94
