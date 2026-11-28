"""Training / evaluation loops and the convergence criterion."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .agents import EpsilonSchedule, TabularAgent
from .env import DiceBoardEnv


@dataclass
class History:
    reward: list = field(default_factory=list)    # per training episode
    moves: list = field(default_factory=list)
    success: list = field(default_factory=list)
    eval_episodes: list = field(default_factory=list)   # checkpoint episode numbers
    eval_reward: list = field(default_factory=list)     # greedy-policy metrics
    eval_moves: list = field(default_factory=list)
    eval_success: list = field(default_factory=list)

    def as_arrays(self):
        return {k: np.asarray(v, dtype=float) for k, v in self.__dict__.items()}


def run_episode(env: DiceBoardEnv, agent: TabularAgent, learn: bool, greedy: bool = False,
                board=None, trace: list | None = None):
    """One game. SARSA-style loop (a' chosen before the update) works for all
    three agents: Q-Learning/Expected SARSA simply ignore a'."""
    s = env.reset(board)
    a = agent.act(s, greedy)
    total, steps, success = 0.0, 0, False
    while True:
        s2, r, done, info = env.step(a)
        total += r
        steps += 1
        terminal = info.event == "goal"          # truncation is NOT a true terminal
        a2 = agent.act(s2, greedy)
        if learn:
            agent.update(s, a, r, s2, a2, terminal)
        if trace is not None:
            trace.append((env.decode(s)[0], info.dice, info.event, env.pos, r))
        s, a = s2, a2
        if done:
            success = terminal
            return total, steps, success


def evaluate(env: DiceBoardEnv, agent: TabularAgent, n_games: int = 1, boards=None):
    """Greedy policy (epsilon = 0), no learning. ``boards`` optionally gives a
    list of evaluation boards (dynamic-board challenge)."""
    R, M, S = [], [], []
    for i in range(n_games):
        b = boards[i % len(boards)] if boards else None
        r, m, s = run_episode(env, agent, learn=False, greedy=True, board=b)
        R.append(r); M.append(m); S.append(s)
    return float(np.mean(R)), float(np.mean(M)), float(np.mean(S))


def train(env: DiceBoardEnv, agent: TabularAgent, episodes: int,
          eps: EpsilonSchedule, eval_every: int = 25, eval_games: int = 1,
          eval_env: DiceBoardEnv | None = None, board_sampler=None, eval_boards=None) -> History:
    h = History()
    eval_env = eval_env or env
    for ep in range(episodes):
        agent.epsilon = eps(ep)
        board = board_sampler(ep) if board_sampler else None
        r, m, s = run_episode(env, agent, learn=True, board=board)
        h.reward.append(r); h.moves.append(m); h.success.append(s)
        if (ep + 1) % eval_every == 0 or ep == 0:
            er, em, es = evaluate(eval_env, agent, eval_games, eval_boards)
            h.eval_episodes.append(ep + 1)
            h.eval_reward.append(er); h.eval_moves.append(em); h.eval_success.append(es)
    return h


def convergence_episode(h: History, reward_tol: float = 0.0, success_tol: float = 0.0):
    """CONVERGENCE CRITERION (used throughout the report):

    The first evaluation checkpoint from which the *greedy* policy keeps
    (a) the final success rate (within ``success_tol``) and
    (b) the final greedy return (within ``reward_tol`` of it)
    at every later checkpoint. With the default tolerances of 0 on a
    deterministic board this means "the greedy policy has stopped changing its
    outcome". Returns None if it never stabilises before the last checkpoint.
    """
    er = np.asarray(h.eval_reward); es = np.asarray(h.eval_success)
    final_r, final_s = er[-1], es[-1]
    ok = (np.abs(er - final_r) <= reward_tol + 1e-9) & (np.abs(es - final_s) <= success_tol + 1e-9)
    if final_s == 0:
        return None
    # last index where criterion fails
    bad = np.flatnonzero(~ok)
    idx = 0 if len(bad) == 0 else bad[-1] + 1
    return int(h.eval_episodes[idx]) if idx < len(ok) else None
