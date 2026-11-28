"""Project demonstration: board -> random play -> learning -> trained play.

    python experiments/demo.py [30|50|100] [Q-Learning|SARSA|"Expected SARSA"]
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dicerl.boards import standard_boards
from dicerl.env import DiceBoardEnv
from dicerl.agents import ALGORITHMS, EpsilonSchedule
from dicerl.train import run_episode, train
from dicerl.planning import bfs_shortest

n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
algo = sys.argv[2] if len(sys.argv) > 2 else "Q-Learning"
board = {b.n: b for b in standard_boards()}[n]
env = DiceBoardEnv(board, seed=0)
agent = ALGORITHMS[algo](env.n_states, 0.1, 0.99, seed=0)


def show(title, greedy):
    trace = []
    r, m, ok = run_episode(env, agent, learn=False, greedy=greedy, trace=trace)
    print(f"\n--- {title}: {m} moves, return {r:.0f}, {'reached goal' if ok else 'did NOT finish'}")
    for pos, dice, ev, new, rew in trace[:40]:
        tag = "" if ev == "normal" else f"  <{ev}>"
        print(f"   {pos:3d} --dice {dice}--> {new:3d}  r={rew:+.0f}{tag}")
    if len(trace) > 40:
        print(f"   ... ({len(trace) - 40} more moves)")


print(board.describe())
k, path, dice = bfs_shortest(board)
print(f"BFS shortest path ({k} rolls): {path}  dice={dice}")

agent.epsilon = 1.0
show("BEFORE training (random policy)", greedy=False)

E = {30: 2000, 50: 3000, 100: 5000}[n]
print(f"\nTraining {algo} for {E} episodes ...")
h = train(env, agent, E, EpsilonSchedule(1, 0.01, int(0.8 * E)), eval_every=E // 10)
for e, mv, rw in zip(h.eval_episodes, h.eval_moves, h.eval_reward):
    print(f"   episode {e:5d}: greedy policy -> {mv:.0f} moves, return {rw:.0f}")

show("AFTER training (greedy learned policy)", greedy=True)
