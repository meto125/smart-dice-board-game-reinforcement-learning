"""Challenges 1, 2, 3 and 6 (Challenge 4: multiplayer.py, Challenge 5: dqn.py).

    python experiments/extensions.py stochastic   Challenge 1: slippery dice and fully random dice
    python experiments/extensions.py shield       Challenge 2: one snake shield, part of the state
    python experiments/extensions.py dynamic      Challenge 3: snakes and ladders change between episodes
    python experiments/extensions.py reward       Challenge 6: reward design, shaping, reward hacking
    python experiments/extensions.py all          everything

Add --quick for a fast smoke run (its files get the suffix _quick, so it never
overwrites the full results).

Outputs: results/ext_<name>.md, results/ext_<name>.json, figures/ext_<name>.png
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dicerl.boards import standard_boards, generate_board, loopy_board
from dicerl.env import DiceBoardEnv, Rewards, apply_dice, N_ACTIONS
from dicerl.agents import ALGORITHMS, QLearning, EpsilonSchedule
from dicerl.train import run_episode, train
from dicerl.planning import (bfs_shortest, value_iteration, greedy_pi, policy_performance,
                             expected_rolls_random_dice)
from dicerl import console, plots
import matplotlib.pyplot as plt

QUICK = "--quick" in sys.argv
TAG = "_quick" if QUICK else ""
ALPHA, GAMMA = 0.1, 0.99
R = Rewards()
WORKERS = max(1, min(8, (os.cpu_count() or 2) // 2))


def progress(label, done, total, t0):
    """Redraw a one-line progress bar (only in a real terminal, not in log files)."""
    if not sys.stderr.isatty():
        return
    filled, used = 30 * done // total, time.time() - t0
    left = f"about {used / done * (total - done):.0f}s left" if 0 < done < total else ""
    sys.stderr.write(f"\r{label:<26} [{'#' * filled}{'.' * (30 - filled)}] {done:3d}/{total} runs  {used:4.0f}s  {left:<18}")
    sys.stderr.write("\n" if done == total else "")
    sys.stderr.flush()


def parallel(fn, jobs, label):
    """Run independent training runs (one per seed/setting) on several cores.
    Results come back in the order of ``jobs``."""
    t0 = time.time()
    progress(label, 0, len(jobs), t0)
    with ProcessPoolExecutor(WORKERS) as ex:
        futures = [ex.submit(fn, j) for j in jobs]
        for done, f in enumerate(as_completed(futures), 1):
            f.result()                                  # stop at once if a run failed
            progress(label, done, len(jobs), t0)
    return [f.result() for f in futures]


def eps_schedule(episodes):
    return EpsilonSchedule(1.0, 0.01, int(0.8 * episodes))


def env_seed(seed):
    """The dice and the agent must not share one random stream."""
    return 10_000 + seed


def write(name, lines, data):
    text = "\n".join(lines)
    print()
    console.show(text)
    (ROOT / f"results/ext_{name}{TAG}.md").write_text(text + "\n", encoding="utf-8")
    with open(ROOT / f"results/ext_{name}{TAG}.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def avg(perfs, key):
    return float(np.mean([p[key] for p in perfs]))


# ======================================================================
# Challenge 1 - random dice (also Environment B)
# ======================================================================
SLIPS = [0.0, 0.25, 0.5, 0.75, 1.0]


def slip_job(job):
    """Train one agent on slippery dice; return the exact performance of its greedy policy."""
    b_idx, algo, slip, seed, episodes = job
    board = standard_boards()[b_idx]
    env = DiceBoardEnv(board, R, slip_prob=slip, seed=env_seed(seed))
    agent = ALGORITHMS[algo](env.n_states, ALPHA, GAMMA, seed=seed)
    eps = eps_schedule(episodes)
    for ep in range(episodes):
        agent.epsilon = eps(ep)
        run_episode(env, agent, learn=True)
    return policy_performance(board, R, greedy_pi(agent.Q), slip_prob=slip)


def td0_job(job):
    """Fully random dice: nothing to decide, so learn to PREDICT. TD(0) estimates
    V(s) = expected rolls left. Step size 1/sqrt(visits(s)): it decays so the estimate
    settles, but slowly enough for values to travel back from the goal on big boards."""
    b_idx, seed, episodes = job
    board = standard_boards()[b_idx]
    exact = expected_rolls_random_dice(board)
    rng = np.random.default_rng(seed)
    V, visits, curve = np.zeros(board.n + 1), np.zeros(board.n + 1), []
    checkpoints = set(np.unique(np.geomspace(10, episodes, 25).astype(int)).tolist())
    for ep in range(1, episodes + 1):
        s = 1
        while s != board.n:
            s2 = apply_dice(board, R, s, 0, int(rng.integers(1, 7)))[0]
            visits[s] += 1
            V[s] += (1 + V[s2] - V[s]) / visits[s] ** 0.5      # one roll used; V(goal) = 0
            s = s2
        if ep in checkpoints:
            curve.append((ep, abs(V[1] - exact[1]) / exact[1]))
    return {"V1": float(V[1]), "curve": curve}


def stochastic():
    boards, algos = standard_boards(), ["Q-Learning", "SARSA"]
    seeds, episodes = (2, 1000) if QUICK else (5, 20000)
    jobs = [(i, a, p, s, episodes) for i in range(3) for a in algos for p in SLIPS for s in range(seeds)]
    res = dict(zip([j[:4] for j in jobs], parallel(slip_job, jobs, "1: slippery dice")))
    td_jobs = [(i, s, 1000 if QUICK else 10000) for i in range(3) for s in range(seeds)]
    td = dict(zip([j[:2] for j in td_jobs], parallel(td0_job, td_jobs, "1: random dice, TD(0)")))

    data, rows = {"slippery": [], "random_dice": []}, []
    uniform = lambda b: np.full((b.n + 1, N_ACTIONS), 1 / N_ACTIONS)
    for i, b in enumerate(boards):
        for p in SLIPS:
            opt = policy_performance(b, R, greedy_pi(value_iteration(b, R, GAMMA, slip_prob=p)), slip_prob=p)
            rnd = policy_performance(b, R, uniform(b), slip_prob=p)
            learned = {a: [res[i, a, p, s] for s in range(seeds)] for a in algos}
            data["slippery"].append({"board": b.name, "slip": p, "optimal": opt, "random": rnd, **learned})
            rows.append([b.name, p, f"{rnd['moves']:.1f}"] +
                        [f"{avg(learned[a], 'moves'):.1f}" for a in algos] + [f"{opt['moves']:.1f}"] +
                        [f"{avg(learned[a], 'return'):.0f}" for a in algos] + [f"{opt['return']:.0f}"] +
                        [f"{100 * avg(learned[a], 'win'):.1f}" for a in algos])
    lines = ["## Challenge 1 - random dice", "",
             "**Slippery dice.** The agent still chooses a value, but with probability p a fair roll replaces it. "
             f"Exact performance of the learned greedy policy, mean of {seeds} seeds, {episodes} training episodes. "
             "Optimal = value iteration.", ""]
    lines += table(["Board", "p", "Moves: random policy", "Moves: Q-Learning", "Moves: SARSA", "Moves: optimal",
                    "Return: Q-Learning", "Return: SARSA", "Return: optimal",
                    "Win %: Q-Learning", "Win %: SARSA"], rows)

    rows = []
    for i, b in enumerate(boards):
        exact = expected_rolls_random_dice(b)[1]
        est = [td[i, s]["V1"] for s in range(seeds)]
        win = {k: policy_performance(b, R, uniform(b), horizon=h, random_dice=True)["win"]
               for k, h in (("N/2", b.n // 2), ("N", b.n), ("4N", 4 * b.n))}
        data["random_dice"].append({"board": b.name, "exact_rolls": float(exact), "td0_rolls": est, "win_within": win})
        rows.append([b.name, f"{exact:.2f}", f"{np.mean(est):.2f} ± {np.std(est):.2f}"] +
                    [f"{100 * w:.1f}%" for w in win.values()])
    lines += ["", "**Fully random dice.** The agent has no decision, so the MDP becomes a Markov chain and learning "
              "becomes prediction. TD(0) learns the expected game length from samples; the exact value comes from a "
              "linear solve.", ""]
    lines += table(["Board", "Expected rolls (exact)", "Expected rolls (TD(0))",
                    "P(win within N/2 rolls)", "P(win within N rolls)", "P(win within 4N rolls)"], rows)
    write("stochastic", lines, data)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for i, (ax, b) in enumerate(zip(axes, boards)):
        d = [x for x in data["slippery"] if x["board"] == b.name]
        ax.plot(SLIPS, [x["random"]["moves"] for x in d], color=plots.COLORS["Random policy"], marker="o", label="Random policy")
        for a, m in zip(algos, "os"):
            ax.plot(SLIPS, [avg(x[a], "moves") for x in d], color=plots.COLORS[a], marker=m, ms=9 if m == "o" else 5, label=a)
        ax.plot(SLIPS, [x["optimal"]["moves"] for x in d], ls="--", lw=1, color=plots.REF, label="Optimal (value iteration)")
        ax.set_title(b.name); ax.set_ylim(bottom=0)
        ax.set_xlabel("Slip probability p (1 = fully random)")
    axes[0].set_ylabel("Expected moves per game"); axes[0].legend(loc="lower right", fontsize=8)
    for i, (b, c) in enumerate(zip(boards, ("#86b6ef", "#2a78d6", "#0d366b"))):
        x = [e for e, _ in td[i, 0]["curve"]]
        axes[3].plot(x, 100 * np.mean([[v for _, v in td[i, s]["curve"]] for s in range(seeds)], axis=0), color=c, label=b.name)
    axes[3].set_xscale("log"); axes[3].set_ylim(bottom=0); axes[3].legend()
    axes[3].set_title("Random dice: TD(0) prediction error")
    axes[3].set_xlabel("Episodes (log)"); axes[3].set_ylabel("Error in expected rolls from square 1 (%)")
    fig.suptitle("Challenge 1: the less control the agent has, the less learning can help", fontsize=12)
    plots.save(fig, ROOT / f"figures/ext_stochastic{TAG}.png")


# ======================================================================
# Challenge 2 - one snake shield
# ======================================================================
SHIELD_SLIP = 0.3
SETUPS = ["No shield", "Shield, not in state", "Shield in state"]


class BlindShieldEnv(DiceBoardEnv):
    """The shield works, but the agent only sees its square (not whether the shield is left)."""
    @property
    def n_states(self): return self.board.n + 1
    def state(self): return self.pos


def shield_job(job):
    b_idx, setup, seed, episodes = job
    board = standard_boards()[b_idx]
    has_shield = setup != "No shield"
    Env = BlindShieldEnv if setup == "Shield, not in state" else DiceBoardEnv
    env = Env(board, R, slip_prob=SHIELD_SLIP, shield=has_shield, seed=env_seed(seed))
    agent = QLearning(env.n_states, ALPHA, GAMMA, seed=seed)
    eps = eps_schedule(episodes)
    for ep in range(episodes):
        agent.epsilon = eps(ep)
        run_episode(env, agent, learn=True)
    pi = greedy_pi(agent.Q)
    if setup == "Shield, not in state":
        pi = np.vstack([pi, pi])                    # same action with or without the shield
    return policy_performance(board, R, pi, slip_prob=SHIELD_SLIP, shield=has_shield)


def shield():
    boards = standard_boards()
    seeds, episodes = (2, 1000) if QUICK else (10, 20000)
    jobs = [(i, u, s, episodes) for i in range(3) for u in SETUPS for s in range(seeds)]
    res = dict(zip([j[:3] for j in jobs], parallel(shield_job, jobs, "2: snake shield")))
    data, rows, exact_rows = [], [], []
    for i, b in enumerate(boards):
        kw = dict(slip_prob=SHIELD_SLIP)
        Q0, Q1 = value_iteration(b, R, GAMMA, **kw), value_iteration(b, R, GAMMA, shield=True, **kw)
        pi0 = greedy_pi(Q0)
        exact = {"No shield": policy_performance(b, R, pi0, **kw),
                 "Shield, not in state": policy_performance(b, R, np.vstack([pi0, pi0]), shield=True, **kw),
                 "Shield in state": policy_performance(b, R, greedy_pi(Q1), shield=True, **kw)}
        n1 = b.n + 1
        best = lambda q: set(np.flatnonzero(q > q.max() - 1e-6))
        differ = [s for s in range(1, b.n) if not best(Q1[s]) & best(Q1[s + n1])]
        entry = {"board": b.name, "exact": exact, "squares_where_shield_changes_action": differ, "learned": {}}
        for u in SETUPS:
            L = entry["learned"][u] = [res[i, u, s] for s in range(seeds)]
            rows.append([b.name, u, f"{avg(L, 'moves'):.2f}", f"{avg(L, 'snakes'):.2f}",
                         f"{avg(L, 'return'):.1f} ± {np.std([p['return'] for p in L]):.1f}", f"{100 * avg(L, 'win'):.1f}"])
        exact_rows.append([b.name] + [f"{exact[u]['return']:.1f}" for u in SETUPS] + [f"{len(differ)} of {b.n - 1}"])
        data.append(entry)
    lines = ["## Challenge 2 - one snake shield", "",
             "State = (square, shield left). The shield is used automatically on the first snake: the agent stays on the "
             f"head instead of sliding. Slippery dice with p = {SHIELD_SLIP}, because with fully chosen dice a trained agent "
             f"simply never lands on a snake. Q-Learning, {seeds} seeds, {episodes} episodes, exact evaluation.", ""]
    lines += table(["Board", "Setup", "Moves", "Snake slides per game", "Return", "Win %"], rows)
    lines += ["", "**What perfect play would score (value iteration).** The middle column plays the best no-shield policy "
              "while holding a shield, so the difference to the last return column is what *knowing* about the shield is worth.", ""]
    lines += table(["Board", "Return: no shield", "Return: shield, ignored by policy", "Return: shield in state",
                    "Squares where the shield changes the best action"], exact_rows)
    write("shield", lines, data)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    cols = ["#1baf7a", "#eb6834", "#2a78d6"]
    for ax, key, title in ((axes[0], "snakes", "Snake slides per game"), (axes[1], "return", "Return per game")):
        for k, u in enumerate(SETUPS):
            x = np.arange(3) + (k - 1) * 0.27
            y = [avg(e["learned"][u], key) for e in data]
            ax.bar(x, y, 0.25, color=cols[k], label=u)
            for xi, yi in zip(x, y):
                ax.text(xi, yi, f"{yi:.2f}" if key == "snakes" else f"{yi:.0f}", ha="center", va="bottom", fontsize=9, color=plots.REF)
        ax.set_xticks(range(3), [b.name for b in boards]); ax.set_title(title); ax.grid(axis="x", visible=False)
        ax.margins(y=0.12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.suptitle(f"Challenge 2: one snake shield (Q-Learning, slip p = {SHIELD_SLIP}, mean of {seeds} seeds)", fontsize=12)
    fig.subplots_adjust(bottom=0.17, top=0.86)
    fig.savefig(ROOT / f"figures/ext_shield{TAG}.png", dpi=150); plt.close(fig)


# ======================================================================
# Challenge 3 - dynamic board (also Environment C)
# ======================================================================
N_TRAIN_BOARDS, N_TEST_BOARDS = (100, 50) if QUICK else (1000, 300)
NORMAL, LADDER, SNAKE, INVALID = range(4)


@lru_cache(maxsize=None)
def board_pool(kind):
    """Random Board-30s (3 snakes, 3 ladders). Training and test boards use different
    seeds, and any test board that also occurs in training is dropped."""
    make = lambda seed: generate_board(30, 3, 3, seed=seed)
    key = lambda b: (tuple(sorted(b.snakes.items())), tuple(sorted(b.ladders.items())))
    train_boards = [make(1_000 + i) for i in range(N_TRAIN_BOARDS)]
    if kind == "train":
        return train_boards
    seen = {key(b) for b in train_boards}
    return [b for b in (make(500_000 + i) for i in range(N_TEST_BOARDS)) if key(b) not in seen]


class LocalViewEnv(DiceBoardEnv):
    """State = what is on each of the next 6 squares (normal / ladder / snake / off the
    board), NOT the square number: 4^6 = 4096 states that mean the same on every board."""
    @property
    def n_states(self): return 4 ** 6
    def state(self):
        code, b = 0, self.board
        for t in range(self.pos + 1, self.pos + 7):
            kind = INVALID if t > b.n else LADDER if t in b.ladders else SNAKE if t in b.snakes else NORMAL
            code = 4 * code + kind
        return code


AGENTS3 = {"Position only, fixed board": (DiceBoardEnv, False),
           "Position only, changing boards": (DiceBoardEnv, True),
           "Sees next 6 squares, changing boards": (LocalViewEnv, True)}


def play_boards(Env, agent, boards):
    """Greedy play, one game per board -> list of (return, moves, won)."""
    env = Env(boards[0], R)
    return [run_episode(env, agent, learn=False, greedy=True, board=b) for b in boards]


def general_job(job):
    name, seed, episodes = job
    Env, changing = AGENTS3[name]
    pool, fixed = board_pool("train"), standard_boards()[0]
    env = Env(fixed, R, seed=env_seed(seed))
    agent, eps = QLearning(env.n_states, ALPHA, GAMMA, seed=seed), eps_schedule(episodes)
    rng = np.random.default_rng(20_000 + seed)
    for ep in range(episodes):
        agent.epsilon = eps(ep)
        run_episode(env, agent, learn=True, board=pool[rng.integers(len(pool))] if changing else fixed)
    summary = lambda games: {"return": float(np.mean([g[0] for g in games])), "moves": float(np.mean([g[1] for g in games])),
                             "win": float(np.mean([g[2] for g in games]))}
    return {"unseen": summary(play_boards(Env, agent, board_pool("test"))),
            "home": summary(play_boards(Env, agent, [fixed]))}


ADAPT_CHECKS = [0, 5, 10, 20, 30, 40, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000]


def adapt_job(job):
    """Learn board A, then the board changes to B and learning goes on with epsilon = 0.1.
    'Keeps old Q-table' continues from A; 'Starts from zero' is a new agent on B."""
    start, seed, pre = job
    A, B = standard_boards()[0], board_pool("test")[seed]
    env = DiceBoardEnv(A, R, seed=env_seed(seed))
    agent = QLearning(env.n_states, ALPHA, GAMMA, seed=seed)
    if start == "Keeps old Q-table":
        eps = eps_schedule(pre)
        for ep in range(pre):
            agent.epsilon = eps(ep)
            run_episode(env, agent, learn=True, board=A)
    agent.epsilon, curve = 0.1, []
    for ep in range(ADAPT_CHECKS[-1] + 1):
        if ep in ADAPT_CHECKS:
            curve.append(play_boards(DiceBoardEnv, agent, [B])[0])
        run_episode(env, agent, learn=True, board=B)
    best = policy_performance(B, R, greedy_pi(value_iteration(B, R, GAMMA)))["return"]
    return {"win": [bool(c[2]) for c in curve], "gap": [float(best - c[0]) for c in curve]}


def dynamic():
    seeds, episodes = (2, 2000) if QUICK else (10, 40000)
    jobs = [(a, s, episodes) for a in AGENTS3 for s in range(seeds)]
    res = dict(zip([j[:2] for j in jobs], parallel(general_job, jobs, "3: unseen boards")))
    test = board_pool("test")
    rnd = [policy_performance(b, R, np.full((31, 6), 1 / 6)) for b in test]
    vi = [policy_performance(b, R, greedy_pi(value_iteration(b, R, GAMMA))) for b in test]
    bfs = float(np.mean([bfs_shortest(b)[0] for b in test]))
    row = lambda name, m, w, r, home: [name, f"{m:.1f}", f"{100 * w:.1f}", f"{r:.0f}", home]
    rows, data = [row("Random policy", avg(rnd, "moves"), avg(rnd, "win"), avg(rnd, "return"), "-")], {"generalisation": {}}
    for a in AGENTS3:
        U, H = [res[a, s]["unseen"] for s in range(seeds)], [res[a, s]["home"] for s in range(seeds)]
        data["generalisation"][a] = {"unseen": U, "home": H}
        rows.append(row(a, avg(U, "moves"), avg(U, "win"), avg(U, "return"), f"{avg(H, 'moves'):.1f} ({100 * avg(H, 'win'):.0f}%)"))
    rows.append(["Re-plan with BFS on every board", f"{bfs:.1f}", "100.0", "-", str(bfs_shortest(standard_boards()[0])[0]) + " (100%)"])
    rows.append(row("Re-plan with value iteration on every board", avg(vi, "moves"), avg(vi, "win"), avg(vi, "return"), "5.0 (100%)"))
    data["reference"] = {"random": {k: avg(rnd, k) for k in rnd[0]}, "vi": {k: avg(vi, k) for k in vi[0]}, "bfs_moves": bfs}

    starts, n_b = ["Keeps old Q-table", "Starts from zero"], 10 if QUICK else 50
    ajobs = [(st, s, 500 if QUICK else 2000) for st in starts for s in range(n_b)]
    ares = dict(zip([j[:2] for j in ajobs], parallel(adapt_job, ajobs, "3: adapting to a change")))
    curves = {st: {k: np.mean([ares[st, s][k] for s in range(n_b)], axis=0) for k in ("win", "gap")} for st in starts}
    data["adaptation"] = {"episodes": ADAPT_CHECKS, **{st: {k: v.tolist() for k, v in c.items()} for st, c in curves.items()}}

    lines = ["## Challenge 3 - dynamic board", "",
             f"**Generalisation.** Q-Learning, {episodes} episodes, {seeds} seeds. Changing boards = a random board per episode "
             f"from {N_TRAIN_BOARDS} Board-30 layouts. Tested with no further learning on {len(test)} boards never seen in "
             "training. A lost game counts as 120 moves (the step limit).", ""]
    lines += table(["Agent", "Moves, unseen boards", "Win %, unseen boards", "Return, unseen boards", "Moves on Board-30 (win %)"], rows)
    lines += ["", f"**Adaptation.** The agent learns Board-30, then the board changes once (mean of {n_b} new boards) and "
              "learning goes on with epsilon = 0.1. Greedy policy on the new board:", ""]
    pick = [0, 10, 50, 100, 200, 500, 1000]
    lines += table(["Episodes after the change"] + [str(e) for e in pick],
                   [[f"Win %: {st.lower()}"] + [f"{100 * curves[st]['win'][ADAPT_CHECKS.index(e)]:.0f}" for e in pick] for st in starts] +
                   [[f"Return below optimal: {st.lower()}"] + [f"{curves[st]['gap'][ADAPT_CHECKS.index(e)]:.0f}" for e in pick] for st in starts])
    write("dynamic", lines, data)

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.4), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    names = ["Random policy"] + list(AGENTS3) + ["Re-plan with BFS"]
    wins = [avg(rnd, "win")] + [avg(data["generalisation"][a]["unseen"], "win") for a in AGENTS3] + [1.0]
    axes[0].barh(names[::-1], [100 * w for w in wins[::-1]], 0.55, color=["#b9b8b2"] + ["#2a78d6"] * 3 + ["#b9b8b2"])
    for y, w in enumerate(wins[::-1]):
        axes[0].text(100 * w + 1, y, f"{100 * w:.0f}%", va="center", fontsize=9, color=plots.REF)
    axes[0].set_xlim(0, 112); axes[0].grid(axis="y", visible=False)
    axes[0].set_title("Games won on boards never seen"); axes[0].set_xlabel("Win % (greedy policy, no further learning)")
    for ax, key, title, scale in ((axes[1], "win", "After the board changes: win %", 100),
                                  (axes[2], "gap", "After the board changes: return below optimal", 1)):
        for st, c in zip(starts, ("#2a78d6", "#eb6834")):
            ax.plot(ADAPT_CHECKS, scale * curves[st][key], color=c, label=st)
        ax.set_xscale("symlog", linthresh=10); ax.set_xticks([0, 10, 100, 1000], ["0", "10", "100", "1000"])
        ax.set_title(title); ax.set_xlabel("Training episodes on the new board (log)"); ax.set_ylim(bottom=0)
    axes[1].legend(loc="lower right")
    fig.suptitle("Challenge 3: what the agent can see decides whether it generalises", fontsize=12)
    plots.save(fig, ROOT / f"figures/ext_dynamic{TAG}.png")


# ======================================================================
# Challenge 6 - reward optimisation
# ======================================================================
PHI = 2.0        # 2 points per square, used by both the shaped and the naive bonus
STEP_REWARD = Rewards(goal=100, ladder=-1, normal=-1, snake=-1, invalid=-10)
VARIANTS = ["Brief's reward", "Step-only", "Brief + shaping", "Brief + naive bonus"]


def phi(square):
    return PHI * square


def extra_reward(variant, old, new, event):
    """What a variant adds to the base reward (used for the exact solution)."""
    if variant == "Brief + shaping":
        return GAMMA * (0.0 if event == "goal" else phi(new)) - phi(old)
    if variant == "Brief + naive bonus":
        return PHI * max(0, new - old)
    return 0.0


class NaiveBonusEnv(DiceBoardEnv):
    """Pays +2 per square gained but takes nothing back after a snake: looks like
    shaping, but it is not potential-based, so it can change the optimal policy."""
    def step(self, action_idx):
        old = self.pos
        s, r, done, info = super().step(action_idx)
        return s, r + PHI * max(0, self.pos - old), done, info


def variant_env(board, variant):
    if variant == "Step-only":
        return DiceBoardEnv(board, STEP_REWARD)
    if variant == "Brief + shaping":
        return DiceBoardEnv(board, R, potential=phi, gamma_shaping=GAMMA)
    return (NaiveBonusEnv if variant == "Brief + naive bonus" else DiceBoardEnv)(board, R)


def exact_optimum(board, variant):
    """Value iteration on the variant's reward -> (does it finish?, moves)."""
    base = STEP_REWARD if variant == "Step-only" else R
    step = {(s, a): apply_dice(board, base, s, 0, a + 1) for s in range(1, board.n) for a in range(N_ACTIONS)}
    Q = np.zeros((board.n + 1, N_ACTIONS))
    for _ in range(5000):
        V, Qn = Q.max(axis=1), np.zeros_like(Q)
        for (s, a), (s2, _, r, ev) in step.items():
            Qn[s, a] = r + extra_reward(variant, s, s2, ev) + (0.0 if ev == "goal" else GAMMA * V[s2])
        done, Q = np.abs(Qn - Q).max() < 1e-8, Qn
        if done:
            break
    p = policy_performance(board, R, greedy_pi(Q))
    return p["win"] > 0.5, p["moves"]


def reward_boards():
    b30, _, b100 = standard_boards()
    return [b30, b100, loopy_board()]


def reward_job(job):
    b_idx, variant, seed, episodes = job
    board = reward_boards()[b_idx]
    env = variant_env(board, variant)
    agent = QLearning(env.n_states, ALPHA, GAMMA, seed=seed)
    # judge every variant the same way: greedy games scored with the brief's reward
    h = train(env, agent, episodes, eps_schedule(episodes), eval_every=25, eval_env=DiceBoardEnv(board, R))
    moves = np.array(h.eval_moves)
    changed = np.flatnonzero(moves != moves[-1])
    trace = []
    run_episode(DiceBoardEnv(board, R), agent, learn=False, greedy=True, trace=trace)
    return {"episodes": h.eval_episodes, "moves": h.eval_moves, "won": bool(h.eval_success[-1]), "return": h.eval_reward[-1],
            "settled": h.eval_episodes[changed[-1] + 1] if len(changed) else h.eval_episodes[0],
            "path": [1] + [int(t[3]) for t in trace]}


def reward():
    boards, seeds = reward_boards(), 2 if QUICK else 10
    episodes = [500, 500, 1000] if QUICK else [5000, 5000, 20000]
    jobs = [(i, v, s, episodes[i]) for i in range(3) for v in VARIANTS for s in range(seeds)]
    res = dict(zip([j[:3] for j in jobs], parallel(reward_job, jobs, "6: reward design")))
    rows, data = [], []
    for i, b in enumerate(boards):
        for v in VARIANTS:
            L = [res[i, v, s] for s in range(seeds)]
            finishes, opt_moves = exact_optimum(b, v)
            won = [x for x in L if x["won"]]
            rows.append([b.name, v, f"finishes in {opt_moves:.0f}" if finishes else "**never finishes**",
                         f"{len(won)}/{seeds}", f"{np.mean([x['moves'][-1] for x in won]):.1f}" if won else "-",
                         f"{np.mean([x['settled'] for x in L]):.0f} ± {np.std([x['settled'] for x in L]):.0f}"])
            data.append({"board": b.name, "variant": v, "bfs": bfs_shortest(b)[0], "optimum_finishes": bool(finishes),
                         "optimum_moves": opt_moves, "won": [x["won"] for x in L], "final_moves": [x["moves"][-1] for x in L],
                         "settled": [x["settled"] for x in L], "example_path": L[0]["path"][:25]})
    lines = ["## Challenge 6 - reward optimisation", "",
             f"Q-Learning, {seeds} seeds, {episodes[0]} episodes ({episodes[2]} on the loopy board). BFS: " +
             ", ".join(f"{b.name} = {bfs_shortest(b)[0]}" for b in boards) + ". Shaping = potential-based with phi(s) = 2s. "
             "Naive bonus = +2 per square gained, nothing taken back after a snake. 'Settled' = first checkpoint after which the "
             "number of greedy moves never changes again.", ""]
    lines += table(["Board", "Reward", "Optimal policy for this reward", "Agents that finish the game", "Moves when finishing",
                    "Settled at episode"], rows)
    lines += ["", "**What the exploit looks like** (greedy path of seed 0 on the loopy board, first 25 squares):", ""]
    lines += [f"- {d['variant']}: {' → '.join(map(str, d['example_path']))}{' ...' if len(d['example_path']) == 25 else ''}"
              for d in data if d["board"] == boards[2].name]
    write("reward", lines, data)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    styles = [("#2a78d6", "-", 2), ("#eb6834", "-", 2), ("#1baf7a", "--", 2), ("#6250d6", "-", 2)]
    for i, (ax, b) in enumerate(zip(axes, boards)):
        for v, (c, ls, lw) in zip(VARIANTS, styles):
            runs = np.array([res[i, v, s]["moves"] for s in range(seeds)])
            ax.plot(res[i, v, 0]["episodes"], runs.mean(0), color=c, ls=ls, lw=lw, label=v)
        ax.axhline(4 * b.n, color=plots.REF, lw=1, ls=":")
        ax.annotate("step limit = never finishes", (0.98, 4 * b.n), xycoords=("axes fraction", "data"), ha="right", va="bottom",
                    fontsize=9, color=plots.REF)
        ax.set_yscale("log"); ax.set_ylim(3, 6 * b.n); ax.set_xscale("log"); ax.set_xlim(left=25)
        ticks = [t for t in (4, 5, 7, 10, 20, 50, 100, 200, 400) if t <= 4 * b.n]
        ax.set_yticks(ticks, [str(t) for t in ticks]); ax.minorticks_off()
        ax.set_title(b.name); ax.set_xlabel("Training episode (log)")
    axes[0].set_ylabel("Moves of the greedy policy (log)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.suptitle(f"Challenge 6: which rewards make the agent finish? (Q-Learning, mean of {seeds} seeds)", fontsize=12)
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.22, top=0.86, wspace=0.15)
    fig.savefig(ROOT / f"figures/ext_reward{TAG}.png", dpi=150); plt.close(fig)


EXPERIMENTS = {"stochastic": stochastic, "shield": shield, "dynamic": dynamic, "reward": reward}

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")       # Windows consoles can't print every symbol
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    chosen = args[0] if args else "all"
    if chosen != "all" and chosen not in EXPERIMENTS:
        sys.exit(f"Unknown experiment '{chosen}'. Choose from: {', '.join(EXPERIMENTS)}, all")
    (ROOT / "results").mkdir(exist_ok=True); (ROOT / "figures").mkdir(exist_ok=True)
    for name in (EXPERIMENTS if chosen == "all" else [chosen]):
        t0 = time.time()
        EXPERIMENTS[name]()
        print(f"\n[{name}: {time.time() - t0:.0f}s]", flush=True)
