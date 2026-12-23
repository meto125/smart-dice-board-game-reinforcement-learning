## Challenge 2 - one snake shield

State = (square, shield left). The shield is used automatically on the first snake: the agent stays on the head instead of sliding. Slippery dice with p = 0.3, because with fully chosen dice a trained agent simply never lands on a snake. Q-Learning, 10 seeds, 20000 episodes, exact evaluation.

| Board | Setup | Moves | Snake slides per game | Return | Win % |
|---|---|---|---|---|---|
| Board-30 | No shield | 6.08 | 0.17 | 128.0 ± 1.1 | 100.0 |
| Board-30 | Shield, not in state | 5.92 | 0.01 | 130.8 ± 0.5 | 100.0 |
| Board-30 | Shield in state | 5.97 | 0.02 | 130.9 ± 0.3 | 100.0 |
| Board-50 | No shield | 6.49 | 0.16 | 132.5 ± 0.8 | 100.0 |
| Board-50 | Shield, not in state | 6.43 | 0.08 | 133.6 ± 0.5 | 100.0 |
| Board-50 | Shield in state | 6.31 | 0.06 | 133.2 ± 0.7 | 100.0 |
| Board-100 | No shield | 10.16 | 0.45 | 168.4 ± 0.4 | 100.0 |
| Board-100 | Shield, not in state | 9.05 | 0.05 | 168.7 ± 0.2 | 100.0 |
| Board-100 | Shield in state | 9.35 | 0.14 | 168.7 ± 0.4 | 100.0 |

**What perfect play would score (value iteration).** The middle column plays the best no-shield policy while holding a shield, so the difference to the last return column is what *knowing* about the shield is worth.

| Board | Return: no shield | Return: shield, ignored by policy | Return: shield in state | Squares where the shield changes the best action |
|---|---|---|---|---|
| Board-30 | 129.4 | 130.8 | 131.4 | 5 of 29 |
| Board-50 | 132.4 | 132.7 | 134.6 | 13 of 49 |
| Board-100 | 169.5 | 169.1 | 170.0 | 17 of 99 |
