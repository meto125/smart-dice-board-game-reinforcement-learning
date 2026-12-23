"""Required experiments: 3 boards x 3 algorithms x several seeds.

Outputs
    results/core.json            all metrics
    results/core_table.md        summary table for the report
    figures/core_<board>.png     reward / moves / success vs episodes
    figures/ql_vs_sarsa.png      Q-Learning vs SARSA (greedy policy quality)
"""
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dicerl.boards import standard_boards
from dicerl.env import DiceBoardEnv, Rewards
from dicerl.agents import ALGORITHMS, EpsilonSchedule
from dicerl.train import train, evaluate, convergence_episode, run_episode
from dicerl.planning import bfs_shortest, value_iteration, greedy_rollout
from dicerl import console, plots
import matplotlib.pyplot as plt

SEEDS = 10
EPISODES = {30: 2000, 50: 3000, 100: 5000}
ALPHA, GAMMA = 0.1, 0.99
EVAL_EVERY = 25

# Reward variants:  python experiments/core.py            -> brief's reward
#                   python experiments/core.py --step     -> -1 per move only
STEP_ONLY = "--step" in sys.argv
REWARD = (Rewards(goal=100, ladder=-1, normal=-1, snake=-1, invalid=-10)
          if STEP_ONLY else Rewards())
TAG = "_step" if STEP_ONLY else ""
(ROOT / "results").mkdir(exist_ok=True); (ROOT / "figures").mkdir(exist_ok=True)


class RandomAgent:
    """Untrained baseline: uniform random dice choice."""
    def __init__(self, seed): self.rng = np.random.default_rng(seed)
    def act(self, s, greedy=False): return int(self.rng.integers(6))
    def update(self, *a): pass


def main():
    out, rows = {}, []
    t0 = time.time()
    for board in standard_boards():
        n, R = board.n, REWARD
        bfs_n, bfs_path, bfs_dice = bfs_shortest(board)
        Qstar = value_iteration(board, R, GAMMA)
        _, opt_moves, opt_ret = greedy_rollout(board, R, Qstar)
        env = DiceBoardEnv(board, R)
        # random-policy baseline (1000 games)
        rnd = RandomAgent(0)
        games = [run_episode(env, rnd, learn=False) for _ in range(1000)]
        rr, rm, rs = (np.mean([g[i] for g in games]) for i in range(3))
        res = {"board": {"n": n, "snakes": board.snakes, "ladders": board.ladders},
               "bfs": {"rolls": bfs_n, "path": bfs_path, "dice": bfs_dice},
               "optimal": {"moves": opt_moves, "return": opt_ret},
               "random": {"return": rr, "moves": rm, "success": rs},
               "algos": {}}
        rows.append((board.name, "Random policy", rm, 100 * rs, rr, None, None, None, None))
        hists = {}
        for name, A in ALGORITHMS.items():
            H, ev, conv = [], [], []
            for seed in range(SEEDS):
                env = DiceBoardEnv(board, R, seed=seed)
                ag = A(env.n_states, ALPHA, GAMMA, seed=seed)
                eps = EpsilonSchedule(1.0, 0.01, int(0.8 * EPISODES[n]))
                h = train(env, ag, EPISODES[n], eps, EVAL_EVERY)
                H.append(h.as_arrays()); ev.append(evaluate(env, ag)); conv.append(convergence_episode(h))
            hists[name] = H
            ev = np.array(ev)
            conv_ok = [c for c in conv if c is not None]
            tr = lambda k: np.mean([h[k] for h in H])                       # whole training
            last = lambda k: np.mean([h[k][-len(h[k]) // 10:] for h in H])   # last 10 %
            n_opt = int(np.sum(np.isclose(ev[:, 0], opt_ret)))
            n_bfs = int(np.sum((ev[:, 1] == bfs_n) & (ev[:, 2] == 1)))
            res["algos"][name] = {
                "train_moves_all": tr("moves"), "train_success_all": tr("success"), "train_return_all": tr("reward"),
                "train_moves_last10": last("moves"), "train_success_last10": last("success"),
                "train_return_last10": last("reward"),
                "greedy_return": ev[:, 0].tolist(), "greedy_moves": ev[:, 1].tolist(),
                "greedy_success": ev[:, 2].tolist(),
                "convergence": conv, "n_reward_optimal": n_opt, "n_bfs_length": n_bfs,
            }
            rows.append((board.name, name, ev[:, 1].mean(), 100 * ev[:, 2].mean(), ev[:, 0].mean(),
                         (np.mean(conv_ok), np.std(conv_ok), len(conv_ok)) if conv_ok else None,
                         n_opt, last("moves"), 100 * last("success")))
            print(f"{board.name} {name:15s} greedy moves={ev[:,1].mean():.2f} ret={ev[:,0].mean():.1f} "
                  f"succ={ev[:,2].mean():.2f} conv={np.mean(conv_ok) if conv_ok else None} "
                  f"opt={n_opt}/{SEEDS}  [{time.time()-t0:.0f}s]", flush=True)
        out[board.name] = res
        plot_board(board, hists, res)
        out[board.name]["_hists"] = hists
    plot_ql_vs_sarsa(out)
    for k in out: out[k].pop("_hists")
    json.dump(out, open(ROOT / f"results/core{TAG}.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    write_table(rows, out)


def plot_board(board, hists, res):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    specs = [("reward", "Total reward per episode"), ("moves", "Moves per episode"),
             ("success", "Success rate (rolling 50 episodes)")]
    for ax, (key, title) in zip(axes, specs):
        for name, H in hists.items():
            runs = np.array([h[key] for h in H])
            plots.band(ax, np.arange(1, runs.shape[1] + 1), runs, name, plots.COLORS[name])
        ax.set_title(title); ax.set_xlabel("Training episode")
    axes[0].axhline(res["optimal"]["return"], ls="--", color=plots.REF, lw=1)
    axes[0].annotate("optimal return", (0.98, res["optimal"]["return"]), xycoords=("axes fraction", "data"),
                     ha="right", va="bottom", color=plots.REF, fontsize=9)
    axes[1].axhline(res["bfs"]["rolls"], ls="--", color=plots.REF, lw=1)
    axes[1].annotate(f"BFS shortest = {res['bfs']['rolls']}", (0.98, res["bfs"]["rolls"]),
                     xycoords=("axes fraction", "data"), ha="right", va="bottom", color=plots.REF, fontsize=9)
    axes[1].set_yscale("log")
    axes[2].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="lower right")
    fig.suptitle(f"{board.name}: {len(board.snakes)} snakes, {len(board.ladders)} ladders  "
                 f"(mean of {SEEDS} seeds, ±1 std, smoothed over 50 episodes)", fontsize=11)
    plots.save(fig, ROOT / f"figures/core{TAG}_{board.name}.png")


def plot_ql_vs_sarsa(out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex="col")
    for j, (bname, res) in enumerate(out.items()):
        for name in ("Q-Learning", "SARSA"):
            H = res["_hists"][name]
            x = H[0]["eval_episodes"]
            for i, key in enumerate(("eval_reward", "eval_moves")):
                runs = np.array([h[key] for h in H])
                m = runs.mean(0)
                axes[i, j].plot(x, m, color=plots.COLORS[name], label=name)
                axes[i, j].fill_between(x, np.percentile(runs, 25, 0), np.percentile(runs, 75, 0),
                                        color=plots.COLORS[name], alpha=0.15, linewidth=0)
        axes[0, j].axhline(res["optimal"]["return"], ls="--", color=plots.REF, lw=1)
        axes[1, j].axhline(res["bfs"]["rolls"], ls="--", color=plots.REF, lw=1)
        axes[0, j].set_title(bname)
        axes[0, j].set_ylim(bottom=max(axes[0, j].get_ylim()[0], -500))
        axes[1, j].set_yscale("log"); axes[1, j].set_xlabel("Training episode")
    axes[0, 0].set_ylabel("Greedy-policy return"); axes[1, 0].set_ylabel("Greedy-policy moves (log)")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("Q-Learning vs SARSA: quality of the greedy policy during training "
                 "(mean, IQR band; dashed = optimal return / BFS length)", fontsize=11)
    plots.save(fig, ROOT / f"figures/ql_vs_sarsa{TAG}.png")


def write_table(rows, out):
    L = ["| Board | Agent | Greedy moves | Success % | Greedy return | Episodes to converge (mean ± sd, n) "
         "| Reward-optimal seeds | Train moves (last 10%) | Train success % (last 10%) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for b, a, m, s, r, c, nopt, lm, ls in rows:
        cs = "—" if c is None else f"{c[0]:.0f} ± {c[1]:.0f} ({c[2]}/{SEEDS})"
        L.append(f"| {b} | {a} | {m:.2f} | {s:.0f} | {r:.1f} | {cs} | "
                 f"{'—' if nopt is None else f'{nopt}/{SEEDS}'} | {'—' if lm is None else f'{lm:.2f}'} | "
                 f"{'—' if ls is None else f'{ls:.0f}'} |")
    L.append("")
    for b, res in out.items():
        L.append(f"- **{b}**: BFS shortest = {res['bfs']['rolls']} rolls; reward-optimal policy = "
                 f"{res['optimal']['moves']} moves, return {res['optimal']['return']:.0f}")
    (ROOT / f"results/core_table{TAG}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print()
    console.show("\n".join(L))


if __name__ == "__main__":
    main()