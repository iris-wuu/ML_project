"""Learn benchmark and constrained policy trees on train (decision 0007).

Usage: python scripts/optimize_policies.py [--depth 2] [--rho 0.5] [--boot 30]

Writes results/policies/<name>.json (tree, leaf conditions, leaf probabilities) and
results/tables/policy_values.csv (DR value of every policy on train, with bootstrap SE, and on val).
Test data is not touched here.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from kuairand_policy.estimation import rewards as rw
from kuairand_policy.policy import optimize as opt
from kuairand_policy.policy.splits import candidate_splits, split_matrix

parser = argparse.ArgumentParser()
parser.add_argument("--depth", type=int, default=2)
parser.add_argument("--rho", type=float, default=0.5)
parser.add_argument("--boot", type=int, default=30)
parser.add_argument("--min-leaf-users", type=int, default=1000)
parser.add_argument("--deltas", default="0.02,0.05,0.1,0.2")
parser.add_argument("--taus", default="none,0.0011,0.001")   # hate-rate caps; "none" = no hate constraint
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
start = time.time()
OUT = Path("results/policies")
OUT.mkdir(parents=True, exist_ok=True)

users = pd.read_parquet("data/processed/users.parquet")
prop = pd.read_csv("data/processed/propensity.csv").sort_values("group")
groups, e = prop.group.tolist(), prop.propensity.to_numpy()
gidx = {g: k for k, g in enumerate(groups)}


def load(split):
    p = pd.read_parquet(f"data/scores/predictions_{split}.parquet")
    shown = p.group.map(gidx).to_numpy()
    m = {y: p[[f"m_{y.removeprefix('y_')}_{g}" for g in groups]].to_numpy(np.float64) for y in rw.OUTCOMES}
    return p, shown, m


def gammas(p, shown, m, method):
    return {y: rw.scores(m[y], shown, p[y].to_numpy(float), e, method) for y in rw.OUTCOMES}


# ---- train tables ----
train, shown, m = load("train")
user_ids = np.sort(train.user_id.unique())
train_users = users.set_index("user_id").loc[user_ids].reset_index()
splits = candidate_splits(train_users)
Z = split_matrix(splits, train_users)
n_rows = pd.Series(1, index=train.user_id).groupby(level=0).sum().loc[user_ids].to_numpy(float)
W = np.column_stack([np.ones(len(user_ids)), rw.bootstrap_user_weights(user_ids, args.boot, args.seed)])
tables_all = tuple(range(W.shape[1]))
sums = {method: {y: opt.pair_sums(opt.user_sums(g, train.user_id.to_numpy(), user_ids), n_rows, W, Z)
                 for y, g in gammas(train, shown, m, method).items()}
        for method in ["dr", "dm"]}
counts = opt.count_sums(Z)
trees = opt.all_trees(len(splits), args.depth)
print(f"{len(splits)} candidate splits, {len(trees)} trees, tables 1 + {args.boot} ({time.time() - start:.0f} s)")

# ---- val rows, for a first held-out look (full evaluation is the next step) ----
val, val_shown, val_m = load("val")
val_gamma = gammas(val, val_shown, val_m, "dr")
val_users = users.set_index("user_id").loc[val.user_id].reset_index()

policies = {}


def keep(name, policy, **info):
    policy.info.update(info)
    policies[name] = policy
    policy.to_json(OUT / f"{name}.json")


K = len(groups)
search = lambda method, objective, **kw: opt.search(trees, splits, groups, sums[method], counts, objective,
                                                   args.rho, args.min_leaf_users, **kw)

# ---- benchmarks (DR) ----
keep("uniform", opt.Policy(splits, opt.Tree(), np.full((1, K), 1 / K), groups), kind="benchmark")
best_group = groups[int(np.argmax(sums["dr"]["y_engage"].total[0]))]
keep("best_fixed_group", opt.Policy(splits, opt.Tree(), np.eye(K)[[gidx[best_group]]], groups), kind="benchmark")
pi_w = {method: search(method, "y_watch") for method in ["dr", "dm"]}
keep("watch_max", pi_w["dr"], kind="benchmark")
keep("engage_unconstrained", search("dr", "y_engage"), kind="benchmark")
print(f"benchmarks done ({time.time() - start:.0f} s)")

# ---- constrained trees: nominal and robust (DR), nominal (DM) ----
deltas = [float(d) for d in args.deltas.split(",")]
taus = [None if t == "none" else float(t) for t in args.taus.split(",")]
for delta in deltas:
    for tau in taus:
        for variant, method, tables in [("nominal", "dr", (0,)), ("robust", "dr", tables_all), ("dm", "dm", (0,))]:
            ref = opt.table_values(pi_w[method], sums[method])["y_watch"]
            pol = search(method, "y_engage", delta=delta, watch_ref=ref, tau=tau, tables=tables)
            name = f"{variant}_d{delta:g}_t{'none' if tau is None else f'{tau:g}'}"
            if pol is None:
                print(f"{name}: infeasible")
                continue
            keep(name, pol, kind=variant, delta=delta, tau=tau)
        print(f"delta={delta} tau={tau} done ({time.time() - start:.0f} s)")

# ---- values: train (table 0 + bootstrap SE) and val, all evaluated with DR ----
w_ref = {"train": opt.table_values(pi_w["dr"], sums["dr"])["y_watch"],
         "val": rw.policy_value(val_gamma["y_watch"], pi_w["dr"].probs_for(val_users))}
rows = []
for name, pol in policies.items():
    tv = opt.table_values(pol, sums["dr"])
    row = dict(policy=name, kind=pol.info.get("kind"), delta=pol.info.get("delta"), tau=pol.info.get("tau"),
               leaves=pol.tree.n_leaves(), conditions=" | ".join(pol.describe()))
    probs_val = pol.probs_for(val_users)
    for y in rw.OUTCOMES:
        row[f"train_{y}"] = tv[y][0]
        row[f"train_{y}_se"] = tv[y][1:].std()
        row[f"val_{y}"] = rw.policy_value(val_gamma[y], probs_val)
    if pol.info.get("delta") is not None:
        d, t = pol.info["delta"], pol.info.get("tau")
        # share of train bootstrap tables where the constraints hold (robust: all by construction)
        ok = tv["y_watch"][1:] >= (1 - d) * w_ref["train"][1:] - 1e-12
        if t is not None:
            ok &= tv["y_hate"][1:] <= t + 1e-12
        row["train_boot_constraints_met"] = ok.mean()
        row["val_watch_met"] = row["val_y_watch"] >= (1 - d) * w_ref["val"]
        row["val_hate_met"] = True if t is None else row["val_y_hate"] <= t
    rows.append(row)
table = pd.DataFrame(rows)
Path("results/tables").mkdir(parents=True, exist_ok=True)
table.to_csv("results/tables/policy_values.csv", index=False)
cols = ["policy", "leaves", "train_y_engage", "train_y_watch", "train_y_hate", "val_y_engage", "val_y_watch",
        "val_y_hate", "train_boot_constraints_met", "val_watch_met", "val_hate_met"]
show = table[[c for c in cols if c in table]].copy()
for c in show.columns:
    if c.startswith(("train_y", "val_y")):
        show[c] = (100 * show[c]).round(3)
print(show.to_string())
print(f"total {time.time() - start:.0f} s")
