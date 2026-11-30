"""Fit outcome models and write reward predictions + diagnostics.

Usage: python scripts/estimate_rewards.py [--processed data/processed] [--out data/scores]

Writes
  data/scores/predictions_{train,val,test}.parquet   m_a(x) for every row, outcome and group
  results/tables/reward_values.csv                   value of "always show group a" by DM / IPW / DR
  results/tables/reward_model_quality.csv            validation log loss, AUC, calibration
The policy step rebuilds DM / IPW / DR scores from the predictions with rewards.scores().
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from kuairand_policy.estimation import rewards as rw

parser = argparse.ArgumentParser()
parser.add_argument("--processed", default="data/processed")
parser.add_argument("--out", default="data/scores")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
start = time.time()

exposures = pd.read_parquet(f"{args.processed}/exposures.parquet")
users = pd.read_parquet(f"{args.processed}/users.parquet")
prop = pd.read_csv(f"{args.processed}/propensity.csv").sort_values("group")
groups = prop.group.tolist()          # fixed group order (alphabetical) used everywhere
e = prop.propensity.to_numpy()

parts = {s: exposures[exposures.split == s].reset_index(drop=True) for s in ["train", "val", "test"]}
frames = {s: rw.model_frame(d, users, groups)[0] for s, d in parts.items()}
shown = {s: d.group.map({g: k for k, g in enumerate(groups)}).to_numpy() for s, d in parts.items()}

# 1. Predictions: cross-fitted on train; a model fit on all of train for val and test.
folds = rw.assign_folds(parts["train"].user_id.to_numpy(), n_folds=5, seed=args.seed)
preds = {s: {} for s in parts}
for y in rw.OUTCOMES:
    preds["train"][y] = rw.crossfit_predictions(frames["train"], parts["train"][y].to_numpy(), folds, groups)
    full = rw.fit_outcome_model(frames["train"], parts["train"][y])
    for s in ["val", "test"]:
        preds[s][y] = rw.predict_all_groups(full, frames[s], groups)
    print(f"{y}: done ({time.time() - start:.0f} s)")

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for s, d in parts.items():
    cols = {f"m_{y.removeprefix('y_')}_{g}": preds[s][y][:, k] for y in rw.OUTCOMES for k, g in enumerate(groups)}
    table = pd.concat([d[["user_id", "video_id", "time_ms", "group"] + rw.OUTCOMES], pd.DataFrame(cols)], axis=1)
    if s == "train":
        table["fold"] = folds
    table.to_parquet(out / f"predictions_{s}.parquet", index=False)

# 2. Value of each "always show group a" policy, with user-bootstrap standard errors.
rows = []
for s in ["train", "val"]:
    d = parts[s]
    weights = rw.bootstrap_user_weights(d.user_id.to_numpy(), n_boot=30, seed=args.seed)  # n x B
    for y in rw.OUTCOMES:
        for method in ["dm", "ipw", "dr"]:
            gamma = rw.scores(preds[s][y], shown[s], d[y].to_numpy(), e, method)
            boot = (weights.T @ gamma) / weights.sum(axis=0)[:, None]                    # B x K
            for k, g in enumerate(groups):
                rows.append(dict(split=s, outcome=y, method=method, group=g,
                                 value=gamma[:, k].mean(), se=boot[:, k].std()))
values = pd.DataFrame(rows)
Path("results/tables").mkdir(parents=True, exist_ok=True)
values.to_csv("results/tables/reward_values.csv", index=False)

# 3. Model quality on validation: fit, calibration, and how much predictions differ between groups.
quality = []
d = parts["val"]
for y in rw.OUTCOMES:
    m = preds["val"][y]
    p_shown = m[np.arange(len(d)), shown["val"]]
    truth = d[y].to_numpy()
    best_overall = values.query("split == 'train' and outcome == @y and method == 'dr'").set_index("group").value.idxmax()
    quality.append(dict(
        outcome=y,
        val_logloss=log_loss(truth, p_shown),
        val_logloss_constant=log_loss(truth, np.full(len(d), parts["train"][y].mean())),
        val_auc=roc_auc_score(truth, p_shown),
        mean_predicted=p_shown.mean(), mean_observed=truth.mean(),
        # Personalization signal: spread of m_a(x) across groups for the same row, relative to its mean,
        # and how often the best group for a row differs from the best group overall.
        relative_spread=np.mean((m.max(1) - m.min(1)) / m.mean(1)),
        share_rows_best_not_overall_best=np.mean(np.array(groups)[m.argmax(1)] != best_overall),
    ))
pd.DataFrame(quality).to_csv("results/tables/reward_model_quality.csv", index=False)

print(pd.DataFrame(quality).round(4).to_string())
print(values.query("split == 'val' and method != 'dm'")
      .pivot_table(index="group", columns=["outcome", "method"], values="value").mul(100).round(3).to_string())
print(f"total {time.time() - start:.0f} s")
