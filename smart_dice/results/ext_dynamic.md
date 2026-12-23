## Challenge 3 - dynamic board

**Generalisation.** Q-Learning, 40000 episodes, 10 seeds. Changing boards = a random board per episode from 1000 Board-30 layouts. Tested with no further learning on 300 boards never seen in training. A lost game counts as 120 moves (the step limit).

| Agent | Moves, unseen boards | Win %, unseen boards | Return, unseen boards | Moves on Board-30 (win %) |
|---|---|---|---|---|
| Random policy | 14.0 | 100.0 | 47 | - |
| Position only, fixed board | 23.4 | 86.0 | -142 | 5.0 (100%) |
| Position only, changing boards | 41.0 | 70.1 | -220 | 18.4 (90%) |
| Sees next 6 squares, changing boards | 6.6 | 99.1 | 126 | 4.5 (100%) |
| Re-plan with BFS on every board | 3.6 | 100.0 | - | 4 (100%) |
| Re-plan with value iteration on every board | 3.7 | 100.0 | 134 | 5.0 (100%) |

**Adaptation.** The agent learns Board-30, then the board changes once (mean of 50 new boards) and learning goes on with epsilon = 0.1. Greedy policy on the new board:

| Episodes after the change | 0 | 10 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|---|
| Win %: keeps old q-table | 86 | 82 | 98 | 100 | 100 | 100 | 100 |
| Win %: starts from zero | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Return below optimal: keeps old q-table | 316 | 209 | 70 | 16 | 15 | 13 | 8 |
| Return below optimal: starts from zero | 84 | 7 | 4 | 4 | 4 | 4 | 3 |
