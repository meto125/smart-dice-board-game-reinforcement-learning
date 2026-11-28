"""Challenge 5 - Deep Q-Network vs tabular Q-Learning on larger boards.

Needs PyTorch:  pip install torch
    python experiments/dqn.py [--quick]

Observation for the network: [position / N, one-hot(position)] plus, for each
of the 6 actions, the normalised displacement it would cause
((landing square - position) / N, or -1 if the move is invalid).
The action-displacement features are what let a network generalise across
squares (and across boards, if you reuse it for Challenge 3) - a pure
one-hot input gives the network nothing to share between squares, so it
would just be a slower Q-table.

Standard DQN components: experience replay, target network (hard update),
epsilon-greedy, Huber loss, Adam.
"""
import sys, time, random
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dicerl.boards import generate_board
from dicerl.env import DiceBoardEnv
from dicerl.agents import QLearning, EpsilonSchedule
from dicerl.train import train, evaluate
from dicerl.planning import bfs_shortest

QUICK = "--quick" in sys.argv


def observe(board, pos):
    x = np.zeros(1 + board.n + 6, dtype=np.float32)
    x[0] = pos / board.n
    x[pos] = 1.0
    for a in range(6):
        t = pos + a + 1
        x[1 + board.n + a] = -1.0 if t > board.n else (board.jump(t) - pos) / board.n
    return x


class QNet(nn.Module):
    def __init__(self, n_in, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 6))

    def forward(self, x):
        return self.net(x)


def train_dqn(board, episodes, seed=0, gamma=0.99, lr=1e-3, batch=64, buffer=50_000,
              target_every=500, warmup=1000, reward_scale=0.01):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    env = DiceBoardEnv(board, seed=seed)
    n_in = 1 + board.n + 6
    q, tgt = QNet(n_in), QNet(n_in)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    mem, eps, steps = deque(maxlen=buffer), EpsilonSchedule(1, 0.01, int(0.8 * episodes)), 0
    curve = []
    for e in range(episodes):
        env.reset(); obs, total = observe(board, env.pos), 0.0
        while True:
            if random.random() < eps(e):
                a = random.randrange(6)
            else:
                with torch.no_grad():
                    a = int(q(torch.from_numpy(obs)).argmax())
            _, r, done, info = env.step(a)
            obs2 = observe(board, env.pos)
            mem.append((obs, a, r * reward_scale, obs2, float(info.event == "goal")))
            obs, total, steps = obs2, total + r, steps + 1
            if len(mem) >= warmup:
                o, a_, r_, o2, d = map(np.array, zip(*random.sample(mem, batch)))
                o, o2 = torch.from_numpy(o), torch.from_numpy(o2)
                with torch.no_grad():
                    y = torch.tensor(r_, dtype=torch.float32) + gamma * (1 - torch.tensor(d, dtype=torch.float32)) * tgt(o2).max(1).values
                pred = q(o).gather(1, torch.tensor(a_).long().unsqueeze(1)).squeeze(1)
                loss = nn.functional.smooth_l1_loss(pred, y)
                opt.zero_grad(); loss.backward(); opt.step()
            if steps % target_every == 0:
                tgt.load_state_dict(q.state_dict())
            if done:
                break
        curve.append(total)
    return q, curve


def greedy_moves(board, q):
    env = DiceBoardEnv(board); env.reset(); moves = 0
    while True:
        with torch.no_grad():
            a = int(q(torch.from_numpy(observe(board, env.pos))).argmax())
        _, r, done, info = env.step(a); moves += 1
        if done:
            return moves, info.event == "goal"


def main():
    for n, k in [(100, 8), (200, 16), (400, 30)]:
        board = generate_board(n, k, k, seed=7, name=f"Board-{n}")
        E = 300 if QUICK else 3000
        t = time.time()
        env = DiceBoardEnv(board, seed=0)
        ag = QLearning(env.n_states, 0.1, 0.99, seed=0)
        train(env, ag, E, EpsilonSchedule(1, 0.01, int(0.8 * E)), eval_every=E)
        _, tm, ts = evaluate(env, ag)
        t_tab = time.time() - t
        t = time.time()
        q, _ = train_dqn(board, E)
        dm, ds = greedy_moves(board, q)
        print(f"{board.name}: BFS={bfs_shortest(board)[0]}  tabular moves={tm:.0f} success={ts:.0f} "
              f"({t_tab:.1f}s)  DQN moves={dm} success={int(ds)} ({time.time()-t:.1f}s)")


if __name__ == "__main__":
    main()
