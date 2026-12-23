"""Model-based baselines: BFS shortest path and value iteration.

These use full knowledge of the board. They are *not* used by the RL agents;
they exist only to judge how good the learned policies are.
"""
from __future__ import annotations

from collections import deque
import numpy as np

from .boards import Board
from .env import Rewards, apply_dice, N_ACTIONS


def bfs_shortest(board: Board) -> tuple[int, list[int], list[int]]:
    """Fewest rolls from square 1 to N when the agent chooses the dice.

    Returns (n_rolls, squares visited, dice used). Invalid moves are never
    useful for the shortest path, so they are skipped.
    """
    parent = {1: (None, None)}
    q = deque([1])
    while q:
        s = q.popleft()
        if s == board.n:
            break
        for d in range(1, 7):
            if s + d > board.n:
                continue
            t = board.jump(s + d)
            if t not in parent:
                parent[t] = (s, d)
                q.append(t)
    path, dice, s = [board.n], [], board.n
    while parent[s][0] is not None:
        p, d = parent[s]
        path.append(p)
        dice.append(d)
        s = p
    return len(dice), path[::-1], dice[::-1]


def bfs_distances(board: Board) -> np.ndarray:
    """Minimum rolls to the goal from every square (reverse BFS)."""
    dist = np.full(board.n + 1, np.inf)
    # forward edges, then reverse search from N
    rev = {s: [] for s in range(1, board.n + 1)}
    for s in range(1, board.n):
        for d in range(1, 7):
            if s + d <= board.n:
                rev[board.jump(s + d)].append(s)
    dist[board.n] = 0
    q = deque([board.n])
    while q:
        t = q.popleft()
        for s in rev[t]:
            if dist[s] == np.inf:
                dist[s] = dist[t] + 1
                q.append(s)
    return dist


def model(board: Board, rewards: Rewards, slip_prob: float = 0.0,
          random_dice: bool = False, shield: bool = False):
    """Tabular model P[s, a] -> list of (prob, s', r, terminal)."""
    n1 = board.n + 1
    n_states = n1 * (2 if shield else 1)
    P = [[[] for _ in range(N_ACTIONS)] for _ in range(n_states)]
    for sh in ([0, 1] if shield else [0]):
        for pos in range(1, board.n):
            s = pos + n1 * sh
            for a in range(N_ACTIONS):
                if random_dice:
                    dist = {d: 1 / 6 for d in range(1, 7)}
                else:
                    dist = {d: slip_prob / 6 for d in range(1, 7)}
                    dist[a + 1] += 1 - slip_prob
                for d, p in dist.items():
                    np_, nsh, r, ev = apply_dice(board, rewards, pos, sh, d)
                    P[s][a].append((p, np_ + n1 * nsh, r, ev == "goal"))
    return P, n_states


def _model_arrays(board, rewards, **model_kw):
    P, n_states = model(board, rewards, **model_kw)
    K = 6
    prob = np.zeros((n_states, N_ACTIONS, K)); nxt = np.zeros((n_states, N_ACTIONS, K), int)
    rew = np.zeros((n_states, N_ACTIONS, K)); term = np.ones((n_states, N_ACTIONS, K), bool)
    for s in range(n_states):
        for a in range(N_ACTIONS):
            for k, (p, s2, r, t) in enumerate(P[s][a]):
                prob[s, a, k], nxt[s, a, k], rew[s, a, k], term[s, a, k] = p, s2, r, t
    return prob, nxt, rew, term


def value_iteration(board: Board, rewards: Rewards, gamma: float = 0.99,
                    tol: float = 1e-8, max_iter: int = 100_000, **model_kw) -> np.ndarray:
    """Optimal Q* for the given reward function (max expected discounted return).
    Rows for the goal square / unused index stay 0."""
    return soft_value_iteration(board, rewards, gamma, 0.0, tol, max_iter, **model_kw)


def soft_value_iteration(board: Board, rewards: Rewards, gamma: float = 0.99, epsilon: float = 0.1,
                         tol: float = 1e-8, max_iter: int = 100_000, **model_kw) -> np.ndarray:
    """Best Q for an agent that will keep acting epsilon-greedily
    (V(s) = (1-eps) max_a Q + eps * mean_a Q). This is the fixed point SARSA
    converges to for a fixed epsilon; epsilon = 0 gives ordinary Q*."""
    prob, nxt, rew, term = _model_arrays(board, rewards, **model_kw)
    Q = np.zeros(prob.shape[:2])
    for _ in range(max_iter):
        V = (1 - epsilon) * Q.max(axis=1) + epsilon * Q.mean(axis=1)
        Qn = (prob * (rew + gamma * np.where(term, 0.0, V[nxt]))).sum(axis=2)
        if np.abs(Qn - Q).max() < tol:
            return Qn
        Q = Qn
    return Q


def greedy_rollout(board: Board, rewards: Rewards, Q: np.ndarray, max_steps=None):
    """Follow argmax-Q on the deterministic board; returns (finished, moves, return)."""
    pos, total, max_steps = 1, 0.0, max_steps or 4 * board.n
    for t in range(1, max_steps + 1):
        a = int(np.argmax(Q[pos]))
        pos, _, r, ev = apply_dice(board, rewards, pos, 0, a + 1)
        total += r
        if ev == "goal":
            return True, t, total
    return False, max_steps, total


def reward_exploitable(board: Board, rewards: Rewards, gamma: float = 0.99) -> bool:
    """True if the reward-optimal policy does NOT finish the game from square 1,
    i.e. the reward function makes some snake/ladder cycle worth farming."""
    Q = value_iteration(board, rewards, gamma, tol=1e-6)
    return not greedy_rollout(board, rewards, Q)[0]


def greedy_pi(Q: np.ndarray) -> np.ndarray:
    """Deterministic greedy policy as a matrix pi[s, a] of probabilities."""
    pi = np.zeros_like(Q)
    pi[np.arange(len(Q)), Q.argmax(axis=1)] = 1.0
    return pi


def policy_performance(board: Board, rewards: Rewards, pi: np.ndarray,
                       horizon: int | None = None, **model_kw) -> dict:
    """Exact performance of a fixed policy pi[s, a], from the start square.

    Pushes the probability distribution over states forward one move at a time
    until the step limit (4N, as in the environment), so there is no sampling
    noise. Returns win probability, expected moves (a lost game counts as
    ``horizon`` moves), expected undiscounted return and expected snake slides.
    """
    prob, nxt, rew, term = _model_arrays(board, rewards, **model_kw)
    n_states, horizon = len(prob), horizon or 4 * board.n
    w = pi[:, :, None] * prob                              # P(action, dice | state)
    T = np.zeros((n_states, n_states))
    s_idx = np.broadcast_to(np.arange(n_states)[:, None, None], w.shape)
    np.add.at(T, (s_idx[~term], nxt[~term]), w[~term])
    r_s, win_s = (w * rew).sum((1, 2)), (w * term).sum((1, 2))
    snake_s = (w * (rew == rewards.snake)).sum((1, 2))
    d = np.zeros(n_states)
    d[1 + (board.n + 1) * int(model_kw.get("shield", False))] = 1.0
    win = moves = ret = snakes = 0.0
    for _ in range(horizon):
        moves += d.sum(); ret += d @ r_s; win += d @ win_s; snakes += d @ snake_s
        d = d @ T
    return {"win": float(win), "moves": float(moves), "return": float(ret), "snakes": float(snakes)}


def expected_rolls_random_dice(board: Board) -> np.ndarray:
    """Exact expected number of rolls to finish when dice are random and
    overshooting means staying put (absorbing Markov chain, solved linearly)."""
    n = board.n
    T = np.zeros((n, n))                    # transient states 1..n-1 -> idx 0..n-2
    for s in range(1, n):
        for d in range(1, 7):
            t = s if s + d > n else board.jump(s + d)
            if t != n:
                T[s - 1, t - 1] += 1 / 6
    T = T[: n - 1, : n - 1]
    E = np.linalg.solve(np.eye(n - 1) - T, np.ones(n - 1))
    return np.concatenate([[np.nan], E, [0.0]])  # index by square
