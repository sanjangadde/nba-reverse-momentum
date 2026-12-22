"""
nba_rm_report.py
===============================================================================
Every number and figure in the NBA reverse-momentum paper, computed from the
backtest engine (nba_rm_backtest.py).  Writes nba_rm_paper/results.json and
nba_rm_paper/fig_*.png; nba_rm_paper.py typesets them.

Selection rule (fixed before looking at test results): among the 3,360 lattice
points (nba_rm_backtest.LATTICE) with at least 200 training trades, take the
highest game-clustered t on the training games.

    python nba_rm_report.py
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nba_rm_data import load, GAMES_PKL
from nba_rm_backtest import OUT_DIR, load_arrays, run, summarize, candidates
from nba_rm_strategy import Params, DEFAULT

PAPER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nba_rm_paper")
MIN_TRADES = 200
N_BOOT = 2000

# reference palette (dataviz skill), light mode, print
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2.0, "legend.frameon": False, "savefig.dpi": 220,
})


def params_of(row: pd.Series) -> Params:
    f = Params.__dataclass_fields__
    return Params(**{k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in f})


def boot_ci(tr: pd.DataFrame, games: list, rng: np.random.Generator) -> tuple:
    """95% CI of net c/contract, resampling games (zero-trade games included)."""
    pg = tr.groupby("game").agg(pnl=("pnl", "sum"), q=("qty", "sum"))
    pg = pg.reindex(games, fill_value=0.0)
    p, q = pg["pnl"].values, pg["q"].values
    n = len(p)
    out = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if q[i].sum() > 0:
            out.append(100 * p[i].sum() / q[i].sum())
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def row(tr: pd.DataFrame, games: list, rng=None) -> dict:
    r = summarize(tr, len(games))
    if rng is not None and len(tr):
        r["ci"] = boot_ci(tr, games, rng)
    return {k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else v) for k, v in r.items()}


# ═══════════════════════════════════════════════════════════════════════════
# EVENT STUDY (figure 1)
# ═══════════════════════════════════════════════════════════════════════════

def event_study(arrs: dict, p: Params, offs: np.ndarray) -> pd.DataFrame:
    """Fade-signed mid path around each burst (one per 60 s per game)."""
    rows = []
    for g, a in arrs.items():
        c = candidates(a, p)
        if len(c) == 0:
            continue
        t, mid, vi = a["t"], a["mid"], a["_vi"]
        tv, mv_all = t[vi], a["_mv"][1]
        last = -1e18
        for i in c:
            if t[i] - last < 60:
                continue
            last = t[i]
            k = np.searchsorted(vi, i)
            s = -np.sign(mv_all[k])
            j = np.searchsorted(tv, t[i] + offs, side="right") - 1
            path = s * (mid[vi[np.clip(j, 0, None)]] - mid[i])
            path[j < 0] = np.nan
            rows.append((g, (t[i] - a["tip"]) / 60.0, *path))
    return pd.DataFrame(rows, columns=["game", "minute"] + [f"o{o}" for o in offs])


def fig_event(E: pd.DataFrame, offs: np.ndarray, path: str) -> dict:
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    out = {}
    post = offs >= 0
    dy = {"1st half": 0.0, "3rd quarter": 0.06, "4th quarter": -0.04}
    for (lab, lo, hi), col in zip([("1st half", -99, 60), ("3rd quarter", 60, 100),
                                   ("4th quarter", 100, 999)], (C1, C2, C3)):
        e = E[(E.minute >= lo) & (E.minute < hi)]
        m = 100 * e[[f"o{o}" for o in offs]].mean().values
        g = e.groupby("game")[[f"o{o}" for o in offs]].mean()
        se = 100 * g.std().values / math.sqrt(len(g))
        ax.fill_between(offs[post], (m - 1.96 * se)[post], (m + 1.96 * se)[post], color=col, alpha=0.13, lw=0)
        ax.plot(offs[post], m[post], color=col, marker="o", ms=3)
        ax.annotate(f"{lab} ({len(e):,} jumps, avg {m[0]:.1f}¢)", (offs[-1], m[-1] + dy[lab]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color=INK)
        out[lab] = {"n": int(len(e)), "pre": float(m[0]), "h30": float(m[offs.tolist().index(30)]),
                    "h120": float(m[offs.tolist().index(120)]), "h600": float(m[-1])}
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlim(0, offs[-1] + 330)
    ax.set_xticks([0, 60, 120, 180, 240, 300, 420, 600])
    ax.set_xlabel("seconds after the jump (a move of 4¢ or more within 30 s)")
    ax.set_ylabel("profit from betting on a\nbounce-back (¢ per contract)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    os.makedirs(PAPER_DIR, exist_ok=True)
    rng = np.random.default_rng(7)
    res = {}
    panel, G = load()
    Gn = G[~G["preseason"]]
    arrs = load_arrays()
    train = sorted(g for g, a in arrs.items() if a["train"])
    test = sorted(g for g, a in arrs.items() if not a["train"])
    A_tr = {g: arrs[g] for g in train}
    A_te = {g: arrs[g] for g in test}
    T = pd.read_pickle(os.path.join(os.path.dirname(GAMES_PKL), "tape.pkl"))
    res["data"] = {
        "games_all": int(len(G)), "games": int(len(arrs)), "train": len(train), "test": len(test),
        "prints": int(sum(len(a["t"]) for a in arrs.values())),
        "contracts": float(T.loc[T["game"].isin(list(arrs)), "size"].sum()),
        "first": str(Gn["tip"].min().date()), "last": str(Gn["tip"].max().date()),
        "split": "2026-02-01", "playoff": int(Gn["playoff"].sum()),
        "seasons": Gn["season"].value_counts().sort_index().to_dict(),
    }
    del T
    ing = panel[(panel["m"] > 25) & (panel["m"] < 160) & panel["game"].isin(list(arrs))]
    res["data"]["spread_1c_share"] = float((ing["spr"] <= 0.0101).mean())
    res["data"]["vol_per_min_median"] = float(ing["vol"].median())
    res["data"]["home_win"] = float(Gn["y"].mean())

    # pregame / in-game calibration (train vs test), favourite-longshot check
    cal = {}
    for lab, gs in (("train", train), ("test", test)):
        P = panel[panel["game"].isin(gs) & (panel["m"] > 25)].copy()
        P["fav"] = np.maximum(P["mid"], 1 - P["mid"])
        P["fwin"] = np.where(P["mid"] >= 0.5, P["y"], 1 - P["y"])
        P["b"] = pd.cut(P["fav"], [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        c = P.groupby("b", observed=True).agg(price=("fav", "mean"), win=("fwin", "mean"))
        cal[lab] = {str(k): [float(v.price), float(v.win)] for k, v in c.iterrows()}
    res["calibration"] = cal

    # ---- event study ------------------------------------------------------
    offs = np.array([-60, -45, -30, -15, 0, 15, 30, 60, 90, 120, 180, 240, 300, 420, 600])
    E = event_study(arrs, Params(window_s=30, thresh=0.04), offs)
    res["event"] = fig_event(E, offs, os.path.join(PAPER_DIR, "fig_event.png"))
    res["event"]["all"] = {f"h{o}": float(100 * E[f"o{o}"].mean()) for o in (30, 120, 600)}
    res["event"]["n"] = int(len(E))

    # ---- grid: train vs test ---------------------------------------------
    Rtr = pd.read_pickle(os.path.join(OUT_DIR, "lattice_train.pkl")).set_index("label")
    Rte = pd.read_pickle(os.path.join(OUT_DIR, "lattice_test.pkl")).set_index("label")
    J = Rtr.join(Rte, lsuffix="_tr", rsuffix="_te", how="inner")
    J = J[(J["trades_tr"] >= 30) & (J["trades_te"] >= 30)]
    res["grid"] = {
        "n_configs": int(len(Rtr)),
        "train_net_pos": int((Rtr["net_c"] > 0).sum()), "train_gross_pos": int((Rtr["gross_c"] > 0).sum()),
        "test_net_pos": int((Rte["net_c"] > 0).sum()),
        "min_trades": MIN_TRADES, "test_gross_pos": int((Rte["gross_c"] > 0).sum()),
        "train_best_t": float(Rtr["t_game"].max()), "test_best_t": float(Rte["t_game"].max()),
        "train_t2": int((Rtr["t_game"] >= 2).sum()), "test_t2": int((Rte["t_game"] >= 2).sum()),
        "train_tneg2": int((Rtr["t_game"] <= -2).sum()), "test_tneg2": int((Rte["t_game"] <= -2).sum()),
        "rank_corr_net": float(J["net_c_tr"].rank().corr(J["net_c_te"].rank())),
        "rank_corr_t": float(J["t_game_tr"].rank().corr(J["t_game_te"].rank())),
        "median_net_tr": float(Rtr["net_c"].median()), "median_net_te": float(Rte["net_c"].median()),
        "taker_med_net_tr": float(Rtr.loc[Rtr["entry"] == "taker", "net_c"].median()),
        "maker_med_net_tr": float(Rtr.loc[Rtr["entry"] == "maker", "net_c"].median()),
    }
    top = Rtr[Rtr["trades"] >= MIN_TRADES].sort_values("t_game", ascending=False)
    top10 = top.head(10)
    res["grid"]["top10"] = [{"label": k, "tr_net": float(v["net_c"]), "tr_t": float(v["t_game"]),
                             "tr_n": int(v["trades"]),
                             "te_net": float(Rte.loc[k, "net_c"]) if k in Rte.index else None,
                             "te_t": float(Rte.loc[k, "t_game"]) if k in Rte.index else None,
                             "te_n": int(Rte.loc[k, "trades"]) if k in Rte.index else None}
                            for k, v in top10.iterrows()]
    # Bonferroni-style bar for 1,080 two-sided tests at 5%
    from scipy.stats import norm
    res["grid"]["bonferroni_t"] = float(norm.ppf(1 - 0.025 / len(Rtr)))
    # did the money-makers repeat?  Compare with what chance alone would give
    # if being profitable in train and in test were unrelated.
    B = Rtr[["net_c"]].join(Rte[["net_c"]], lsuffix="_tr", rsuffix="_te", how="inner").dropna()
    ptr, pte = (B["net_c_tr"] > 0), (B["net_c_te"] > 0)
    res["grid"]["repeat"] = {
        "n": int(len(B)), "train_pos": int(ptr.sum()), "test_pos": int(pte.sum()),
        "both_pos": int((ptr & pte).sum()),
        "both_expected_if_chance": float(ptr.mean() * pte.mean() * len(B)),
        "train_pos_then_test_pos_share": float(pte[ptr].mean()) if ptr.any() else float("nan"),
        "train_pos_mean_test_net": float(B.loc[ptr, "net_c_te"].mean()) if ptr.any() else float("nan"),
        "taker_pos_any": int(((B["net_c_tr"] > 0) | (B["net_c_te"] > 0))[
            Rtr.loc[B.index, "entry"] == "taker"].sum()),
        "taker_n": int((Rtr.loc[B.index, "entry"] == "taker").sum()),
        "short_hold_pos_any": int(((B["net_c_tr"] > 0) | (B["net_c_te"] > 0))[
            Rtr.loc[B.index, "exit"] != "settle"].sum()),
        "short_hold_n": int((Rtr.loc[B.index, "exit"] != "settle").sum()),
    }
    anypos = (B["net_c_tr"] > 0) | (B["net_c_te"] > 0)
    ms = (Rtr.loc[B.index, "entry"] == "maker") & (Rtr.loc[B.index, "exit"] == "settle")
    # quick in-and-out trades (fixed-time exit): split by whether the setting bet
    # often enough (>= MIN_TRADES in BOTH periods) for its result to mean anything
    nt = Rtr.loc[B.index, "trades"].values.clip(max=None)
    nte = Rte.loc[B.index, "trades"].values
    often = (nt >= MIN_TRADES) & (nte >= MIN_TRADES)
    short = (Rtr.loc[B.index, "exit"] != "settle").values
    takeshort = short & (Rtr.loc[B.index, "entry"] == "taker").values
    res["grid"]["repeat"].update({
        "short_often_n": int((short & often).sum()),
        "short_often_pos_any": int((short & often & anypos.values).sum()),
        "short_rare_pos_any": int((short & ~often & anypos.values).sum()),
        "short_rare_pos_median_bets": float(pd.Series(nt[short & ~often & anypos.values]).median())
        if (short & ~often & anypos.values).any() else 0.0,
        "taker_short_n": int(takeshort.sum()),
        "taker_short_often_n": int((takeshort & often).sum()),
        "taker_short_often_pos_any": int((takeshort & often & anypos.values).sum()),
        "settle_n": int((~short).sum()),
        "settle_pos_any": int((~short & anypos.values).sum()),
    })
    fam = {}
    for name, mask in (("maker_settle", ms), ("taker_settle", (Rtr.loc[B.index, "entry"] == "taker")
                                                   & (Rtr.loc[B.index, "exit"] == "settle"))):
        fam[name] = {"n": int(mask.sum()),
                     "mean_tr": float(B.loc[mask, "net_c_tr"].mean()), "mean_te": float(B.loc[mask, "net_c_te"].mean()),
                     "pos_tr": float((B.loc[mask, "net_c_tr"] > 0).mean()), "pos_te": float((B.loc[mask, "net_c_te"] > 0).mean())}
    res["grid"]["families"] = fam
    q = short & often & anypos.values
    if q.any():
        k = B.index[q][0]
        res["grid"]["quick_exception"] = {"label": k, "tr": float(B.loc[k, "net_c_tr"]), "te": float(B.loc[k, "net_c_te"]),
                                          "t_tr": float(Rtr.loc[k, "t_game"]), "t_te": float(Rte.loc[k, "t_game"])}
    res["grid"]["repeat"].update({
        "any_pos": int(anypos.sum()),
        "any_pos_maker_settle": int((anypos & ms).sum()),
        "maker_settle_n": int(ms.sum()),
        "both_pos_maker_settle": int((ptr & pte & ms).sum()),
    })

    # figure 2: train vs test net per config
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    x, y = J["net_c_tr"].clip(-8, 8), J["net_c_te"].clip(-8, 8)
    ax.scatter(x, y, s=9, color=C1, alpha=0.45, lw=0)
    sel = top.index[0]
    if sel in J.index:
        ax.scatter([J.loc[sel, "net_c_tr"]], [J.loc[sel, "net_c_te"]], s=40, color=C2,
                   edgecolor="white", lw=1.2, zorder=3)
        ax.annotate("best in training", (J.loc[sel, "net_c_tr"], J.loc[sel, "net_c_te"]), xytext=(5, -10),
                    textcoords="offset points", fontsize=7.5, color=INK)
    ax.axhline(0, color=INK2, lw=0.6); ax.axvline(0, color=INK2, lw=0.6)
    lim = (-8, 8)
    ax.plot(lim, lim, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("training games: profit (¢ per contract)"); ax.set_ylabel("testing games: profit (¢ per contract)")
    fig.tight_layout(); fig.savefig(os.path.join(PAPER_DIR, "fig_grid.png")); plt.close(fig)

    # ---- headline strategies on train & test -----------------------------
    canon = DEFAULT
    best = params_of(top.iloc[0])
    strategies = {
        "canonical": canon,
        "canonical_follow": replace(canon, direction=+1),
        "selected": best,
        "selected_follow": replace(best, direction=+1),
    }
    res["selected_label"] = best.label()
    res["selected_params"] = best.asdict()
    res["canonical_label"] = canon.label()
    res["strategies"] = {}
    curves = {}
    for name, p in strategies.items():
        d = {}
        for lab, A, gs in (("train", A_tr, train), ("test", A_te, test)):
            tr = run(A, p)
            d[lab] = row(tr, gs, rng)
            if lab == "test":
                curves[name] = tr
        res["strategies"][name] = {"label": p.label(), **d}
        print(f"  {name:18s} {p.label():32s} train {d['train']['net_c']:+.2f}c t={d['train']['t_game']:+.2f}   "
              f"test {d['test']['net_c']:+.2f}c t={d['test']['t_game']:+.2f}  CI {d['test'].get('ci')}")

    # ---- random-timing control for the selected config -------------------
    # same entry/exit, but the entry time is a uniform random game minute and the
    # side fades whatever the last window's move was: does the burst add anything?
    ctrl = {}
    for lab, A, gs in (("train", A_tr, train), ("test", A_te, test)):
        nets = []
        for seed in range(5):
            r2 = np.random.default_rng(100 + seed)
            parts = []
            for g in gs:
                m0 = float(r2.uniform(best.min_minute, min(best.max_minute, 140.0)))
                q = replace(best, vol_norm=False, thresh=1e-6, min_minute=m0)
                parts.append(run({g: A[g]}, q))
            tr = pd.concat([x for x in parts if len(x)], ignore_index=True)
            nets.append(row(tr, gs))
        ctrl[lab] = {"net_c": float(np.mean([x["net_c"] for x in nets])),
                     "gross_c": float(np.mean([x["gross_c"] for x in nets])),
                     "net_c_runs": [float(x["net_c"]) for x in nets],
                     "trades": float(np.mean([x["trades"] for x in nets]))}
        print(f"  random-timing control {lab}: net {ctrl[lab]['net_c']:+.2f}c  runs {np.round(ctrl[lab]['net_c_runs'], 2)}")
    res["control_random"] = ctrl

    # ---- sensitivity on test (selected + canonical) ----------------------
    sens = {}
    for name, p in (("canonical", canon), ("selected", best)):
        s = {}
        for lab, q in [("base", p), ("no fees", None), ("latency 0s", replace(p, latency_s=0.0)),
                       ("latency 3s", replace(p, latency_s=3.0)), ("latency 5s", replace(p, latency_s=5.0)),
                       ("10 contracts", replace(p, contracts=10)), ("1000 contracts", replace(p, contracts=1000))]:
            tr = run(A_te, p, fees=False) if q is None else run(A_te, q)
            s[lab] = row(tr, test)
        sens[name] = s
    # parameter neighbourhood of the selected config (test)
    nb = {}
    # the neighbouring lattice points: one step either way on each setting
    step = 1.0 if best.vol_norm else 0.02
    unit = "sd" if best.vol_norm else "c"
    shown = (lambda v: f"{v:g}") if best.vol_norm else (lambda v: f"{100 * v:g}")
    cand = [(f"threshold {shown(best.thresh - step)}{unit}", replace(best, thresh=round(best.thresh - step, 4))),
            (f"threshold {shown(best.thresh + step)}{unit}", replace(best, thresh=round(best.thresh + step, 4))),
            (f"window {best.window_s / 2:g}s", replace(best, window_s=best.window_s / 2)),
            (f"window {best.window_s * 2:g}s", replace(best, window_s=best.window_s * 2))]
    if best.entry == "maker":
        for o in (best.maker_offset - 0.01, best.maker_offset + 0.01):
            if 0.005 < o < 0.035:
                cand.append((f"offset {100 * o:g}c", replace(best, maker_offset=round(o, 2))))
    for lab, q in cand:
        if q.thresh > 0 and q.window_s >= 10:
            nb[lab] = row(run(A_te, q), test)
    sens["neighbourhood"] = nb
    res["sensitivity"] = sens

    # ---- breakdowns of the selected config on all games ------------------
    allg = sorted(arrs)
    tr_all = run(arrs, best)
    tr_all["season"] = tr_all["game"].map(G.set_index("game")["season"])
    tr_all["playoff"] = tr_all["game"].map(G.set_index("game")["playoff"])
    tr_all["phase"] = pd.cut(tr_all["minute"], [-1e9, 60, 100, 1e9], labels=["1st half", "Q3", "Q4"])
    tr_all["fadeto"] = np.where((tr_all["mid0"] < 0.5) == (tr_all["side"] > 0), "underdog", "favourite")
    bd = {}
    for col in ("phase", "fadeto", "playoff"):
        bd[col] = {str(k): {"n": int(len(v)), "net_c": float(100 * v["pnl"].sum() / v["qty"].sum()),
                            "gross_c": float(100 * v["gross"].sum() / v["qty"].sum())}
                   for k, v in tr_all.groupby(col, observed=True)}
    # entry timing: the vol-scaled threshold is still warming up on the quiet
    # pre-game book right after tip, so early bursts clear 4 sigma easily
    tr_all["mb"] = pd.cut(tr_all["minute"], [0, 5, 15, 60, 1e9], labels=["0-5", "5-15", "15-60", "60+"])
    bd["entry_minute"] = {
        str(k): {sp: {"n": int(len(w)), "net_c": float(100 * w["pnl"].sum() / max(w["qty"].sum(), 1))}
                 for sp, w in (("train", v[v["train"]]), ("test", v[~v["train"]]))}
        for k, v in tr_all.groupby("mb", observed=True)}
    bd["median_entry_minute"] = float(tr_all["minute"].median())
    res["breakdown"] = bd
    # power: games needed for the selected edge to reach t = 2 (one trade per game)
    pc = 100 * tr_all["pnl"] / tr_all["qty"]
    sd = float(pc.std())
    res["power"] = {"sd_c": sd, "trades_all": int(len(tr_all)), "net_all": float(pc.mean()),
                    "t_all": float(pc.mean() / (sd / math.sqrt(len(pc)))),
                    "n_for_t2_at_1c": float((2 * sd / 1.0) ** 2),
                    "n_for_t2_at_test": float((2 * sd / max(res["strategies"]["selected"]["test"]["net_c"], 0.1)) ** 2)}

    # figure 3: cumulative P&L on test, per 100 contracts
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    order = {g: i for i, g in enumerate(test)}
    for (name, lab), col in zip([("canonical", "basic version"),
                                 ("selected", "best setting from training"),
                                 ("canonical_follow", "opposite bet (follow the jump)")],
                                (C1, C2, C3)):
        tr = curves[name]
        pg = tr.groupby("game")["pnl"].sum().reindex(test, fill_value=0.0).cumsum()
        ax.plot(np.arange(len(pg)), pg.values, color=col, lw=1.8)
        ax.annotate(lab, (len(pg) - 1, pg.values[-1]), xytext=(4, 6 if name == "selected" else 0),
                    textcoords="offset points",
                    va="center", fontsize=7.5, color=INK)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlim(0, len(test) * 1.55)
    ax.set_xlabel("testing games in date order (Feb - Nov 2026)")
    ax.set_ylabel("running total profit ($)\n100 contracts per bet")
    fig.tight_layout(); fig.savefig(os.path.join(PAPER_DIR, "fig_equity.png")); plt.close(fig)

    with open(os.path.join(PAPER_DIR, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"  wrote {PAPER_DIR}/results.json and figures")


if __name__ == "__main__":
    main()
