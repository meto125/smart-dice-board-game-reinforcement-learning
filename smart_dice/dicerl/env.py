"""Smart Dice Board Game environment.

Core version: the agent chooses the dice value (1-6), so the transition is
deterministic. Optional switches turn on the advanced challenges:

* ``slip_prob``  - with this probability the chosen value is replaced by a fair
                   random roll (stochastic transitions, Challenge 1 / Env B).
* ``random_dice``- the agent has no control at all: every step is a fair roll
                   (pure Markov chain; the action is ignored).
* ``shield``     - the agent owns one snake shield (Challenge 2). Landing on a
                   snake head while the shield is available consumes it and
                   the agent stays on the head square instead of sliding.
                   The remaining shield is part of the state.

Invalid-move rule (documented, as the brief requires):
    If position + dice > N the move is rejected, the agent STAYS where it is
    and receives the invalid-move penalty (-10). The episode continues.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .boards import Board

ACTIONS = (1, 2, 3, 4, 5, 6)
N_ACTIONS = len(ACTIONS)


@dataclass
class Rewards:
    goal: float = 100.0
    ladder: float = 20.0
    normal: float = -1.0
    snake: float = -20.0
    invalid: float = -10.0


@dataclass
class StepInfo:
    event: str          # "goal" | "ladder" | "snake" | "shielded" | "normal" | "invalid"
    dice: int           # dice value actually applied
    truncated: bool = False


def apply_dice(b: Board, R: Rewards, pos: int, shield_left: int, dice: int):
    """Pure transition function: returns (new_pos, new_shield, reward, event).

    Shared by the environment and by the model-based baselines (BFS / value
    iteration) so that both use exactly the same rules.
    """
    target = pos + dice
    if target > b.n:                       # documented invalid-move rule
        return pos, shield_left, R.invalid, "invalid"
    if target in b.ladders:
        pos, reward, event = b.ladders[target], R.ladder, "ladder"
    elif target in b.snakes:
        if shield_left:
            shield_left, pos, reward, event = 0, target, R.normal, "shielded"
        else:
            pos, reward, event = b.snakes[target], R.snake, "snake"
    else:
        pos, reward, event = target, R.normal, "normal"
    if pos == b.n:                         # goal reward replaces the others
        reward, event = R.goal, "goal"
    return pos, shield_left, reward, event


class DiceBoardEnv:
    def __init__(self, board: Board, rewards: Rewards | None = None,
                 max_steps: int | None = None, slip_prob: float = 0.0,
                 random_dice: bool = False, shield: bool = False,
                 seed: int | None = None, potential=None, gamma_shaping: float = 0.99):
        # potential: optional f(square) -> float. Adds F = gamma*phi(s') - phi(s)
        # (Ng et al. 1999): changes learning speed but provably not the optimal policy.
        # The guarantee needs phi(terminal) = 0, so the goal move also pays F = -phi(s).
        self.potential, self.gamma_shaping = potential, gamma_shaping
        self.board = board
        self.rewards = rewards or Rewards()
        self.max_steps = max_steps or 4 * board.n
        self.slip_prob = slip_prob
        self.random_dice = random_dice
        self.shield = shield
        self.rng = np.random.default_rng(seed)
        self.pos = 1
        self.shield_left = int(shield)
        self.t = 0

    # ----- state encoding ----------------------------------------------
    @property
    def n_states(self) -> int:
        # index 0 unused so that state index == square number
        return (self.board.n + 1) * (2 if self.shield else 1)

    def state(self) -> int:
        return self.pos + (self.board.n + 1) * self.shield_left

    def decode(self, s: int) -> tuple[int, int]:
        return s % (self.board.n + 1), s // (self.board.n + 1)

    # ----- dynamics ----------------------------------------------------
    def reset(self, board: Board | None = None) -> int:
        if board is not None:          # dynamic-board challenge
            self.board = board
        self.pos = 1
        self.shield_left = int(self.shield)
        self.t = 0
        return self.state()

    def step(self, action_idx: int):
        """Apply action index 0..5 (dice value action_idx + 1).

        Returns (next_state, reward, done, info). ``done`` is True when the
        goal is reached or the step limit is hit (``info.truncated``).
        """
        self.t += 1
        dice = ACTIONS[action_idx]
        if self.random_dice or (self.slip_prob > 0 and self.rng.random() < self.slip_prob):
            dice = int(self.rng.integers(1, 7))

        old = self.pos
        self.pos, self.shield_left, reward, event = apply_dice(
            self.board, self.rewards, self.pos, self.shield_left, dice)
        if self.potential is not None:         # potential-based shaping, with phi(goal) = 0
            phi_new = 0.0 if event == "goal" else self.potential(self.pos)
            reward += self.gamma_shaping * phi_new - self.potential(old)
        done = event == "goal"
        truncated = (not done) and self.t >= self.max_steps
        return self.state(), reward, done or truncated, StepInfo(event, dice, truncated)
