"""Candidate yes/no splits of user state for the policy tree (decision 0007).

Each split is a readable condition such as "hist_n > 46" or "watched dance before". Numeric thresholds are
fixed from training users, so the same split can be applied to val/test users.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

FOLLOW_ORDER = ["0", "(0,10]", "(10,50]", "(50,100]", "(100,150]", "(150,250]", "(250,500]", "500+"]
FANS_ORDER = ["0", "[1,10)", "[10,100)", "[100,1k)", "[1k,5k)", "[5k,1w)", "[1w,10w)", "[10w,100w)", "[100w,1000w)"]

# Groups that most users never watched in their history (median share 0): split on "watched before".
SPARSE_GROUPS = ["anime", "dance", "games", "music", "sports"]


@dataclass(frozen=True)
class Split:
    name: str          # readable label, e.g. "hist_n > 46"
    feature: str
    op: str            # ">", "==", "in"
    value: object

    def apply(self, users):
        """Boolean array: True for users that satisfy the condition."""
        x = users[self.feature]
        if self.op == ">":
            return (x > self.value).to_numpy()
        if self.op == "==":
            return (x == self.value).to_numpy()
        if self.op == "in":
            return x.isin(self.value).to_numpy()
        raise ValueError(self.op)

    def to_dict(self):
        value = list(self.value) if isinstance(self.value, (list, tuple)) else self.value
        if isinstance(value, np.generic):
            value = value.item()
        return dict(name=self.name, feature=self.feature, op=self.op, value=value)


def candidate_splits(train_users):
    """About two dozen readable splits; numeric thresholds are terciles of training users."""
    splits = [
        Split("high_active", "user_active_degree", "==", "high_active"),
        Split("full_active", "user_active_degree", "==", "full_active"),
        Split("follows > 100", "follow_user_num_range", "in", FOLLOW_ORDER[4:]),
        Split("follows > 250", "follow_user_num_range", "in", FOLLOW_ORDER[6:]),
        Split("fans >= 100", "fans_user_num_range", "in", FANS_ORDER[3:]),
        Split("account > 2 years", "register_days_range", "==", "730+"),
        Split("live streamer", "is_live_streamer", "==", 1),
        Split("video author", "is_video_author", "==", 1),
        Split("engaged before", "hist_engage_rate", ">", 0),
    ]
    for col in ["hist_n", "hist_watch_rate"]:
        for q in [1 / 3, 2 / 3]:
            t = round(float(train_users[col].quantile(q)), 3)
            splits.append(Split(f"{col} > {t:g}", col, ">", t))
    for g in sorted(c.removeprefix("hist_share_") for c in train_users.columns
                    if c.startswith("hist_share_") and c != "hist_share_other"):
        col = f"hist_share_{g}"
        if g in SPARSE_GROUPS:
            splits.append(Split(f"watched {g} before", col, ">", 0))
        else:
            t = round(float(train_users[col].median()), 3)
            splits.append(Split(f"{g} share > {t:g}", col, ">", t))
    return splits


def split_matrix(splits, users):
    """users x C 0/1 matrix of split conditions."""
    return np.column_stack([s.apply(users) for s in splits]).astype(np.float64)
