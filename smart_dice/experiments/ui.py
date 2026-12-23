"""Build the game page: train the agents, then write ui/game.html.

    python experiments/ui.py            (about a minute; then open ui/game.html)

The page only *plays*: every agent in it is a Q-table trained here with the same
code, seeds and settings as the experiments (seed 0 of each).
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from dicerl.boards import standard_boards, loopy_board
from dicerl.env import DiceBoardEnv, Rewards
from dicerl.agents import ALGORITHMS, QLearning, EpsilonSchedule
from dicerl.train import run_episode, train
from dicerl.planning import bfs_shortest
from multiplayer import TwoPlayerEnv

EPISODES = {30: 2000, 50: 3000, 100: 5000}
STAGES = [0, 25, 100, 500]                       # plus the end of training
SLIP = 0.3
STEP = Rewards(goal=100, ladder=-1, normal=-1, snake=-1, invalid=-10)


class Snapshots(EpsilonSchedule):
    """The usual epsilon schedule, which also copies the Q-table at chosen episodes."""
    def __init__(self, agent, episodes, stages):
        super().__init__(1.0, 0.01, int(0.8 * episodes))
        self.agent, self.stages, self.saved = agent, stages, []

    def __call__(self, episode):
        if episode in self.stages:
            self.saved.append(self.agent.Q.copy())
        return super().__call__(episode)


def core_job(b_idx, algo):
    board = standard_boards()[b_idx]
    env = DiceBoardEnv(board, seed=0)
    agent, E = ALGORITHMS[algo](env.n_states, 0.1, 0.99, seed=0), EPISODES[board.n]
    eps = Snapshots(agent, E, STAGES)
    train(env, agent, E, eps, eval_every=25)
    return f"core/{board.n}/{algo}", [pack(q) for q in eps.saved + [agent.Q]]


def shield_job(b_idx, _):
    board = standard_boards()[b_idx]
    env = DiceBoardEnv(board, slip_prob=SLIP, shield=True, seed=10_000)
    agent, eps = QLearning(env.n_states, 0.1, 0.99, seed=0), EpsilonSchedule(1.0, 0.01, 16_000)
    for ep in range(20_000):
        agent.epsilon = eps(ep)
        run_episode(env, agent, learn=True)
    return f"shield/{board.n}", [pack(agent.Q)]


def loop_job(_, reward):
    board, R = loopy_board(), Rewards() if reward == "brief" else STEP
    env = DiceBoardEnv(board, R)
    agent = QLearning(env.n_states, 0.1, 0.99, seed=0)
    train(env, agent, 20_000, EpsilonSchedule(1.0, 0.01, 16_000), eval_every=25, eval_env=DiceBoardEnv(board))
    return f"loop/{reward}", [pack(agent.Q)]


def race_job(*_):
    env = TwoPlayerEnv(standard_boards()[0], SLIP, seed=2)
    ag, eps = QLearning(env.n_states, 0.1, 0.99, seed=0), EpsilonSchedule(1, 0.01, 40_000)
    for e in range(50_000):
        ag.epsilon = eps(e)
        s = env.reset(); a = ag.act(s)
        while True:
            s2, r, done, res = env.step(a)
            a2 = ag.act(s2)
            ag.update(s, a, r, s2, a2, done and res != "timeout")
            s, a = s2, a2
            if done: break
    return "race", [pack(ag.Q)]


def pack(Q):
    """Round to keep the page small, but never so much that a best dice changes."""
    for digits in range(2, 17):
        P = np.round(Q, digits)
        if ((P == P.max(1, keepdims=True)) == (Q == Q.max(1, keepdims=True))).all():
            return P.ravel().tolist()
    return Q.ravel().tolist()


def main():
    t0 = time.time()
    jobs = [(race_job, 0, 0)] + [(shield_job, i, 0) for i in (2, 1, 0)] + [(loop_job, 0, r) for r in ("brief", "step")]
    jobs += [(core_job, i, a) for i in (2, 1, 0) for a in ALGORITHMS]
    Q = {}
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) // 2))) as ex:
        for k, f in enumerate([ex.submit(fn, i, a) for fn, i, a in jobs], 1):
            name, tables = f.result()
            Q[name] = tables
            print(f"  [{k:2d}/{len(jobs)}] {name}  ({time.time() - t0:.0f}s)", flush=True)
    boards = {}
    for key, b in [(str(b.n), b) for b in standard_boards()] + [("loop", loopy_board())]:
        boards[key] = {"n": b.n, "ladders": b.ladders, "snakes": b.snakes, "bfs": bfs_shortest(b)[0]}
    data = json.dumps({"boards": boards, "Q": Q, "stages": STAGES, "episodes": EPISODES, "slip": SLIP},
                      separators=(",", ":"))
    page = (ROOT / "ui/template.html").read_text(encoding="utf-8").replace("/*DATA*/null", data)
    (ROOT / "ui/game.html").write_text(page, encoding="utf-8")
    print(f"wrote ui/game.html ({len(page) // 1024} KB, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
