## Challenge 2 - one snake shield

State = (square, shield left). The shield is used automatically on the first snake: the agent stays on the head instead of sliding. Slippery dice with p = 0.3, because with fully chosen dice a trained agent simply never lands on a snake. Q-Learning, 2 seeds, 1000 episodes, exact evaluation.

| Board | Setup | Moves | Snake slides per game | Return | Win % |
|---|---|---|---|---|---|
| Board-30 | No shield | 5.34 | 0.10 | 119.3 ± 3.5 | 100.0 |
| Board-30 | Shield, not in state | 5.04 | 0.00 | 117.7 ± 0.1 | 100.0 |
| Board-30 | Shield in state | 5.41 | 0.02 | 120.9 ± 5.2 | 100.0 |
| Board-50 | No shield | 6.09 | 0.15 | 130.8 ± 0.5 | 100.0 |
| Board-50 | Shield, not in state | 5.87 | 0.01 | 131.6 ± 1.1 | 100.0 |
| Board-50 | Shield in state | 5.97 | 0.01 | 129.7 ± 1.0 | 100.0 |
| Board-100 | No shield | 9.50 | 0.28 | 166.0 ± 0.4 | 100.0 |
| Board-100 | Shield, not in state | 9.57 | 0.03 | 165.4 ± 1.5 | 100.0 |
| Board-100 | Shield in state | 9.34 | 0.04 | 166.4 ± 0.0 | 100.0 |

**What perfect play would score (value iteration).** The middle column plays the best no-shield policy while holding a shield, so the difference to the last return column is what *knowing* about the shield is worth.

| Board | Return: no shield | Return: shield, ignored by policy | Return: shield in state | Squares where the shield changes the best action |
|---|---|---|---|---|
| Board-30 | 129.4 | 130.8 | 131.4 | 5 of 29 |
| Board-50 | 132.4 | 132.7 | 134.6 | 13 of 49 |
| Board-100 | 169.5 | 169.1 | 170.0 | 17 of 99 |
