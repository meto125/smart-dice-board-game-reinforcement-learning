"""Challenge 4 - two players racing on the same board.

Rules added to make the players actually interact:
  * players alternate turns; dice are slippery (prob p the chosen value is
    replaced by a fair roll) so the race is not decided in advance;
  * BUMP rule: landing exactly on the opponent's square sends them back to 1.
State = (my position, opponent position) -> (N+1)^2 tabular states.
Opponent = rule-based "greedy": picks the dice value that lands furthest ahead.
Reward: +100 win, -100 loss, -1 per own turn (other events unshaped).

    python experiments/multiplayer.py [--quick]
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dicerl.boards import standard_boards
from dicerl.agents import QLearning, SARSA, EpsilonSchedule

QUICK = "--quick" in sys.argv


def move(board, pos, dice):
    t = pos + dice
    return pos if t > board.n else board.jump(t)


def greedy_choice(board, pos, rng=None):
    return max(range(6), key=lambda a: move(board, pos, a + 1))


class TwoPlayerEnv:
    def __init__(self, board, slip=0.3, seed=0, max_turns=None):
        self.b, self.slip, self.rng = board, slip, np.random.default_rng(seed)
        self.max_turns = max_turns or 4 * board.n
        self.n_states = (board.n + 1) ** 2

    def state(self):
        return self.me * (self.b.n + 1) + self.opp

    def reset(self):
        self.me, self.opp, self.t = 1, 1, 0
        if self.rng.random() < 0.5:          # random first player
            self._opp_turn()
        return self.state()

    def _roll(self, a):
        return int(self.rng.integers(1, 7)) if self.rng.random() < self.slip else a + 1

    def _opp_turn(self):
        self.opp = move(self.b, self.opp, self._roll(greedy_choice(self.b, self.opp)))
        if self.opp == self.me and self.opp != 1:
            self.me = 1

    def step(self, a):
        self.t += 1
        self.me = move(self.b, self.me, self._roll(a))
        if self.me == self.opp and self.me != 1:
            self.opp = 1                      # bump
        if self.me == self.b.n:
            return self.state(), 100.0, True, "win"
        self._opp_turn()
        if self.opp == self.b.n:
            return self.state(), -100.0, True, "loss"
        if self.t >= self.max_turns:
            return self.state(), -1.0, True, "timeout"
        return self.state(), -1.0, False, ""


def play(env, policy, games):
    wins = 0
    for _ in range(games):
        s = env.reset()
        while True:
            s, r, done, res = env.step(policy(s))
            if done:
                wins += res == "win"; break
    return wins / games


def main():
    board = standard_boards()[0]             # Board-30 -> 961 states
    episodes, games = (2000, 200) if QUICK else (50000, 5000)
    rng = np.random.default_rng(0)
    print(f"{board.name}, slip=0.3, bump rule, opponent = greedy heuristic")
    env = TwoPlayerEnv(board, seed=1)
    print(f"  random agent      win rate: {play(env, lambda s: int(rng.integers(6)), games):.3f}")
    print(f"  greedy (mirror)   win rate: {play(env, lambda s: greedy_choice(board, s // (board.n + 1)), games):.3f}")
    for A in (QLearning, SARSA):
        env = TwoPlayerEnv(board, seed=2)
        ag = A(env.n_states, 0.1, 0.99, seed=0)
        eps = EpsilonSchedule(1, 0.01, int(0.8 * episodes))
        for e in range(episodes):
            ag.epsilon = eps(e)
            s = env.reset(); a = ag.act(s)
            while True:
                s2, r, done, res = env.step(a)
                a2 = ag.act(s2)
                ag.update(s, a, r, s2, a2, done and res != "timeout")
                s, a = s2, a2
                if done: break
        win = play(TwoPlayerEnv(board, seed=3), lambda s: ag.act(s, greedy=True), games)
        print(f"  {A.name:17s} win rate: {win:.3f}")


if __name__ == "__main__":
    main()
