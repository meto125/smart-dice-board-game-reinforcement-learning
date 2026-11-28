"""Tabular RL agents: Q-Learning, SARSA and Expected SARSA.

All three share the same Q-table, epsilon-greedy behaviour policy and
hyper-parameters; they differ only in the TD target:

    Q-Learning     : r + gamma * max_a' Q(s', a')            (off-policy)
    SARSA          : r + gamma * Q(s', a'),  a' ~ eps-greedy  (on-policy)
    Expected SARSA : r + gamma * sum_a' pi(a'|s') Q(s', a')   (on-policy, lower variance)
"""
from __future__ import annotations

import numpy as np

from .env import N_ACTIONS


class EpsilonSchedule:
    """Exponential decay from eps_start to eps_end over ``decay_episodes``."""

    def __init__(self, start=1.0, end=0.01, decay_episodes=1000):
        self.start, self.end, self.decay = start, end, decay_episodes

    def __call__(self, episode: int) -> float:
        frac = min(1.0, episode / max(1, self.decay))
        return self.start * (self.end / self.start) ** frac


class TabularAgent:
    name = "base"

    def __init__(self, n_states: int, alpha=0.1, gamma=0.99, seed=0):
        self.Q = np.zeros((n_states, N_ACTIONS))
        self.alpha, self.gamma = alpha, gamma
        self.rng = np.random.default_rng(seed)
        self.epsilon = 1.0

    # epsilon-greedy with random tie-breaking (important: Q starts at 0)
    def greedy(self, s: int) -> int:
        q = self.Q[s]
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def act(self, s: int, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return self.greedy(s)

    def policy_probs(self, s: int) -> np.ndarray:
        q = self.Q[s]
        best = q == q.max()
        p = np.full(N_ACTIONS, self.epsilon / N_ACTIONS)
        p[best] += (1 - self.epsilon) / best.sum()
        return p

    def update(self, s, a, r, s2, a2, terminal: bool):
        target = r if terminal else r + self.gamma * self.bootstrap(s2, a2)
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def bootstrap(self, s2, a2) -> float:
        raise NotImplementedError


class QLearning(TabularAgent):
    name = "Q-Learning"

    def bootstrap(self, s2, a2):
        return self.Q[s2].max()


class SARSA(TabularAgent):
    name = "SARSA"

    def bootstrap(self, s2, a2):
        return self.Q[s2, a2]


class ExpectedSARSA(TabularAgent):
    name = "Expected SARSA"

    def bootstrap(self, s2, a2):
        return float(self.policy_probs(s2) @ self.Q[s2])


ALGORITHMS = {"Q-Learning": QLearning, "SARSA": SARSA, "Expected SARSA": ExpectedSARSA}
