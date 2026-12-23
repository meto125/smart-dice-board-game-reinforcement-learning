| Board | Agent | Greedy moves | Success % | Greedy return | Episodes to converge (mean ± sd, n) | Reward-optimal seeds | Train moves (last 10%) | Train success % (last 10%) |
|---|---|---|---|---|---|---|---|---|
| Board-30 | Random policy | 12.07 | 100 | 57.7 | — | — | — | — |
| Board-30 | Q-Learning | 5.00 | 100 | 138.0 | 525 ± 131 (10/10) | 10/10 | 5.02 | 100 |
| Board-30 | SARSA | 4.00 | 100 | 118.0 | 80 ± 46 (10/10) | 0/10 | 4.03 | 100 |
| Board-30 | Expected SARSA | 4.00 | 100 | 118.0 | 68 ± 48 (10/10) | 0/10 | 4.03 | 100 |
| Board-50 | Random policy | 20.97 | 100 | 44.8 | — | — | — | — |
| Board-50 | Q-Learning | 4.00 | 100 | 139.0 | 245 ± 383 (10/10) | 10/10 | 4.04 | 100 |
| Board-50 | SARSA | 4.00 | 100 | 139.0 | 180 ± 271 (10/10) | 10/10 | 4.05 | 100 |
| Board-50 | Expected SARSA | 4.00 | 100 | 139.0 | 85 ± 62 (10/10) | 10/10 | 4.05 | 100 |
| Board-100 | Random policy | 41.88 | 100 | 26.9 | — | — | — | — |
| Board-100 | Q-Learning | 7.00 | 100 | 178.0 | 145 ± 252 (10/10) | 10/10 | 7.07 | 100 |
| Board-100 | SARSA | 7.00 | 100 | 178.0 | 360 ± 642 (10/10) | 10/10 | 7.05 | 100 |
| Board-100 | Expected SARSA | 7.00 | 100 | 178.0 | 28 ± 8 (10/10) | 10/10 | 7.07 | 100 |

- **Board-30**: BFS shortest = 4 rolls; reward-optimal policy = 5 moves, return 138
- **Board-50**: BFS shortest = 4 rolls; reward-optimal policy = 4 moves, return 139
- **Board-100**: BFS shortest = 7 rolls; reward-optimal policy = 7 moves, return 178
