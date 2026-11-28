"""Board definition and a validated random board generator."""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
import numpy as np


@dataclass
class Board:
    n: int
    snakes: dict[int, int] = field(default_factory=dict)   # head -> tail
    ladders: dict[int, int] = field(default_factory=dict)  # bottom -> top
    name: str = ""

    def jump(self, sq: int) -> int:
        return self.ladders.get(sq, self.snakes.get(sq, sq))

    def describe(self) -> str:
        lad = ", ".join(f"{a}->{b}" for a, b in sorted(self.ladders.items()))
        snk = ", ".join(f"{a}->{b}" for a, b in sorted(self.snakes.items()))
        return f"{self.name or 'board'} (N={self.n})\n  ladders: {lad}\n  snakes : {snk}"


def is_valid(board: Board) -> bool:
    """Validity rules used by the generator.

    * no snake/ladder starts on square 1 or N, and no snake ends on N;
    * every endpoint is a distinct square (so jumps never chain and a square
      can't be both a ladder and a snake);
    * the goal is reachable when the agent chooses its dice.
    """
    ends = []
    for a, b in board.ladders.items():
        if not (1 < a < b <= board.n):
            return False
        ends += [a, b]
    for a, b in board.snakes.items():
        if not (1 <= b < a < board.n):
            return False
        ends += [a, b]
    if len(ends) != len(set(ends)) or 1 in board.ladders or 1 in board.snakes:
        return False
    return reachable(board)


def reachable(board: Board) -> bool:
    seen, q = {1}, deque([1])
    while q:
        s = q.popleft()
        if s == board.n:
            return True
        for d in range(1, 7):
            t = s + d
            if t > board.n:
                continue
            t = board.jump(t)
            if t not in seen:
                seen.add(t)
                q.append(t)
    return False


def generate_board(n: int, n_snakes: int, n_ladders: int, seed: int = 0,
                   name: str = "", max_len_frac: float = 0.5,
                   reject_exploitable: bool = True, rewards=None, gamma: float = 0.99) -> Board:
    """Random valid board. Jump lengths are between 3 and max_len_frac * n.

    With ``reject_exploitable`` the board is also rejected when, under the
    given reward function, the optimal policy would farm a ladder/snake cycle
    instead of finishing (see planning.reward_exploitable)."""
    rng = np.random.default_rng(seed)
    max_len = max(4, int(max_len_frac * n))
    for _ in range(10_000):
        used: set[int] = {1, n}
        ladders, snakes, ok = {}, {}, True
        for kind, count in (("L", n_ladders), ("S", n_snakes)):
            for _ in range(count):
                for _try in range(200):
                    length = int(rng.integers(3, max_len + 1))
                    if kind == "L":
                        a = int(rng.integers(2, n - 3))
                        b = a + length
                        if b >= n:     # ladder tops strictly below goal
                            continue
                    else:
                        a = int(rng.integers(4, n))
                        b = a - length
                        if b < 2:
                            continue
                    if a in used or b in used:
                        continue
                    used |= {a, b}
                    (ladders if kind == "L" else snakes)[a] = b
                    break
                else:
                    ok = False
        board = Board(n, snakes, ladders, name or f"N{n}")
        if ok and is_valid(board):
            if reject_exploitable:
                from .env import Rewards
                from .planning import reward_exploitable
                if reward_exploitable(board, rewards or Rewards(), gamma):
                    continue
            return board
    raise RuntimeError("could not generate a valid board")


def loopy_board() -> Board:
    """Board-30 *without* the exploit filter: contains the cycle
    5->8 (ladder), 9->15 (ladder), 17->4 (snake) worth +20 per lap.
    Used for the reward-hacking experiment (Challenge 6)."""
    return generate_board(30, 3, 3, seed=1, name="Board-30-loopy", reject_exploitable=False)


# Fixed boards for the three required experiments (seeded -> reproducible).
def standard_boards() -> list[Board]:
    return [
        generate_board(30, 3, 3, seed=1, name="Board-30"),
        generate_board(50, 5, 5, seed=2, name="Board-50"),
        generate_board(100, 8, 8, seed=3, name="Board-100"),
    ]
