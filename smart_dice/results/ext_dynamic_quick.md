## Challenge 3 - dynamic board

**Generalisation.** Q-Learning, 2000 episodes, 2 seeds. Changing boards = a random board per episode from 100 Board-30 layouts. Tested with no further learning on 50 boards never seen in training. A lost game counts as 120 moves (the step limit).

| Agent | Moves, unseen boards | Win %, unseen boards | Return, unseen boards | Moves on Board-30 (win %) |
|---|---|---|---|---|
| Random policy | 14.1 | 100.0 | 47 | - |
| Position only, fixed board | 27.5 | 83.0 | -178 | 5.0 (100%) |
| Position only, changing boards | 36.7 | 73.0 | -271 | 4.5 (100%) |
| Sees next 6 squares, changing boards | 5.0 | 100.0 | 128 | 5.5 (100%) |
| Re-plan with BFS on every board | 3.7 | 100.0 | - | 4 (100%) |
| Re-plan with value iteration on every board | 3.9 | 100.0 | 137 | 5.0 (100%) |

**Adaptation.** The agent learns Board-30, then the board changes once (mean of 10 new boards) and learning goes on with epsilon = 0.1. Greedy policy on the new board:

| Episodes after the change | 0 | 10 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|---|
| Win %: keeps old q-table | 70 | 90 | 100 | 100 | 100 | 100 | 100 |
| Win %: starts from zero | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Return below optimal: keeps old q-table | 425 | 35 | 21 | 21 | 21 | 21 | 12 |
| Return below optimal: starts from zero | 81 | 0 | 0 | 0 | 0 | 0 | 0 |
