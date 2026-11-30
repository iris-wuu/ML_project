"""Counterfactual reward estimation (proposal eqs. 1-5, decision 0006).

For every exposure i and every group a we estimate what outcome r would have been had a video
from group a been shown:
    DM:  m_a(x_i)
    IPW: 1{A_i = a} * Y_i / e_a
    DR:  m_a(x_i) + 1{A_i = a} * (Y_i - m_a(x_i)) / e_a
m_a(x) is an outcome model; on train it is cross-fitted (the model that predicts row i never saw
user i), on val/test it is the model fit on all of train. e_a is the group's propensity.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

OUTCOMES = ["y_engage", "y_watch", "y_hate"]
CATEGORICAL = ["user_active_degree", "follow_user_num_range", "fans_user_num_range", "register_days_range"]

# One setting for all outcomes: the smallest of the three compared on validation (decision 0006).
# Larger trees overfit the rare hate events.
MODEL_PARAMS = dict(num_leaves=7, min_child_samples=500, n_estimators=200, learning_rate=0.03,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)


def model_frame(exposures, users, groups):
    """Join user features onto exposures; returns (X with a 'group' column, feature names)."""
    features = [c for c in users.columns if c not in ("user_id", "split")]
    d = exposures.merge(users.drop(columns="split"), on="user_id", how="left")
    X = d[features].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    X["group"] = pd.Categorical(d["group"], categories=groups)
    return X, features + ["group"]


def fit_outcome_model(X, y):
    return lgb.LGBMClassifier(**MODEL_PARAMS).fit(X, y)


def predict_all_groups(model, X, groups):
    """n x K matrix: predicted outcome for each row if each group had been shown."""
    out = np.empty((len(X), len(groups)), dtype=np.float32)
    Xg = X.copy()
    for k, g in enumerate(groups):
        Xg["group"] = pd.Categorical([g] * len(X), categories=groups)
        out[:, k] = model.predict_proba(Xg)[:, 1]
    return out


def assign_folds(user_ids, n_folds=5, seed=0):
    """Fold number for each row; every row of a user gets the same fold."""
    users = np.unique(user_ids)
    fold_of_user = pd.Series(np.random.default_rng(seed).permutation(len(users)) % n_folds, index=users)
    return fold_of_user.loc[user_ids].to_numpy()


def crossfit_predictions(X, y, folds, groups):
    """Cross-fitted n x K predictions: rows in fold k are predicted by a model fit on the other folds."""
    out = np.empty((len(X), len(groups)), dtype=np.float32)
    for k in np.unique(folds):
        held_out = folds == k
        model = fit_outcome_model(X[~held_out], y[~held_out])
        out[held_out] = predict_all_groups(model, X[held_out], groups)
    return out


def scores(m, shown, y, propensity, method="dr"):
    """n x K score matrix Gamma for one outcome.

    m: n x K predictions, shown: n-vector of shown group indices, y: n-vector of outcomes,
    propensity: K-vector e_a.
    """
    n, K = m.shape
    indicator = np.zeros((n, K))
    indicator[np.arange(n), shown] = 1.0
    if method == "dm":
        return m.astype(float)
    if method == "ipw":
        return indicator * y[:, None] / propensity[None, :]
    if method == "dr":
        return m + indicator * (y[:, None] - m) / propensity[None, :]
    raise ValueError(method)


def policy_value(gamma, policy, weights=None):
    """Estimated value (1/n) sum_i sum_a pi(a|x_i) Gamma_i(a)  (proposal eq. 7).

    policy: n x K probabilities (or a K-vector for a policy that ignores x).
    weights: optional n-vector of bootstrap row weights.
    """
    per_row = (np.broadcast_to(policy, gamma.shape) * gamma).sum(axis=1)
    if weights is None:
        return per_row.mean()
    return (weights * per_row).sum() / weights.sum()


def bootstrap_user_weights(user_ids, n_boot=30, seed=0):
    """n x B row weights: in resample b, each row counts as often as its user was drawn.

    Resampling users (not rows) keeps each user's exposures together, because outcomes
    within a user are correlated.
    """
    users, row_user = np.unique(user_ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(users), np.full(len(users), 1 / len(users)), size=n_boot)  # B x users
    return draws[:, row_user].T.astype(np.float32)
