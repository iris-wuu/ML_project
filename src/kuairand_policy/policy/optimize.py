"""Constrained policy trees (proposal eq. 9, decision 0007).

A policy is a tree of depth <= 2 whose leaves hold category probabilities p[leaf, group]. Given the tree, every
policy value is linear in p, so the best leaf probabilities solve a small LP:

    maximize    V^E_0(p)
    subject to  V^W_t(p) >= (1 - delta) * V^W_t(pi^W)   for every table t used
                V^H_t(p) <= tau                         for every table t used
                sum_a p[l, a] = 1,  0 <= p[l, a] <= rho

Table 0 is the full training sample; tables 1..B are user-bootstrap resamples. "Nominal" uses table 0 only,
"robust" uses all tables. The tree search tries every tree built from the candidate splits and keeps the
feasible one with the highest objective.

Speed trick: X is per user, so each user's DR scores are summed once (U: users x K). Sums over any leaf of any
depth-2 tree are then combinations of the precomputed pairwise sums P[s, t] = sum over users with split s and
split t true.
"""

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from kuairand_policy.policy.splits import Split


# ---------- sums over users and pairs of splits ----------

def user_sums(gamma, row_users, user_ids):
    """users x K sums of row scores, users in the order of user_ids."""
    index = pd.Index(user_ids).get_indexer(row_users)
    out = np.zeros((len(user_ids), gamma.shape[1]))
    np.add.at(out, index, gamma)
    return out


@dataclass
class PairSums:
    """Per-table, per-group sums of one outcome's scores, divided by each table's number of rows.

    total[t, k]: over all users; pair[s, u, t, k]: over users where split s and split u are both true
    (pair[s, s] = users where split s is true).
    """
    total: np.ndarray
    pair: np.ndarray


def pair_sums(U, n_rows, W, Z):
    """U: users x K score sums; n_rows: users; W: users x T table weights; Z: users x C splits."""
    N = W.T @ n_rows                                   # rows in each table
    V = (W[:, :, None] * U[:, None, :]) / N[None, :, None]   # users x T x K
    T, K = V.shape[1:]
    V2 = V.reshape(len(U), T * K)
    C = Z.shape[1]
    pair = np.stack([(Z * Z[:, [s]]).T @ V2 for s in range(C)]).reshape(C, C, T, K)
    return PairSums(total=V.sum(axis=0), pair=pair)


def count_sums(Z):
    """Number of users per split pair, in the PairSums shape (T = K = 1), for leaf-size checks."""
    return PairSums(total=np.full((1, 1), float(len(Z))), pair=(Z.T @ Z)[:, :, None, None])


# ---------- trees ----------

@dataclass(frozen=True)
class Tree:
    """root split; left = optional split for users where root is False; right = same for root True.
    Leaf order: [left side ..., right side ...], each side as [split True, split False] or one leaf."""
    root: int | None = None
    left: int | None = None
    right: int | None = None

    def n_leaves(self):
        if self.root is None:
            return 1
        return (2 if self.left is not None else 1) + (2 if self.right is not None else 1)


def all_trees(n_splits, depth):
    trees = [Tree()]
    if depth >= 1:
        trees += [Tree(s) for s in range(n_splits)]
    if depth >= 2:
        for s in range(n_splits):
            others = [None] + [c for c in range(n_splits) if c != s]
            trees += [Tree(s, l, r) for l in others for r in others if not (l is None and r is None)]
    return trees


def leaf_values(tree, ps):
    """L x T x K sums for each leaf of the tree (from PairSums ps, or from a users count matrix)."""
    P, total = ps.pair, ps.total
    if tree.root is None:
        return total[None]
    s, l, r = tree.root, tree.left, tree.right
    root_true = P[s, s]
    root_false = total - root_true
    leaves = []
    if l is None:
        leaves.append(root_false)
    else:
        l_true = P[l, l] - P[s, l]
        leaves += [l_true, root_false - l_true]
    if r is None:
        leaves.append(root_true)
    else:
        leaves += [P[s, r], root_true - P[s, r]]
    return np.stack(leaves)


def leaf_counts(tree, counts):
    """Number of users per leaf; counts = PairSums of a users x 1 x 1 ones table."""
    return leaf_values(tree, counts)[:, 0, 0]


# ---------- LP for leaf probabilities ----------

def solve_leaves(obj, rho, watch=None, watch_min=None, hate=None, tau=None, tables=(0,)):
    """Best leaf probabilities for a fixed tree, or None if infeasible.

    obj, watch, hate: L x T x K leaf sums; watch_min: T-vector (1 - delta) V^W_t(pi^W).
    """
    L, _, K = obj.shape
    A_ub, b_ub = [], []
    for t in tables:
        if watch is not None:
            A_ub.append(-watch[:, t, :].ravel())
            b_ub.append(-watch_min[t])
        if hate is not None:
            A_ub.append(hate[:, t, :].ravel())
            b_ub.append(tau)
    res = linprog(-obj[:, 0, :].ravel(),
                  A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                  A_eq=np.kron(np.eye(L), np.ones(K)), b_eq=np.ones(L),
                  bounds=(0, rho), method="highs")
    if res.status != 0:
        return None
    return res.x.reshape(L, K), -res.fun


# ---------- search ----------

@dataclass
class Policy:
    splits: list                  # Split objects referenced by the tree
    tree: Tree
    probs: np.ndarray             # L x K
    groups: list
    info: dict = field(default_factory=dict)

    def leaf_of(self, users):
        """Leaf index for each user (same order as leaf_values)."""
        if self.tree.root is None:
            return np.zeros(len(users), dtype=int)
        root = self.splits[self.tree.root].apply(users)
        leaf = np.zeros(len(users), dtype=int)
        n_left = 1
        if self.tree.left is not None:
            n_left = 2
            leaf[~root] = np.where(self.splits[self.tree.left].apply(users)[~root], 0, 1)
        if self.tree.right is not None:
            leaf[root] = np.where(self.splits[self.tree.right].apply(users)[root], n_left, n_left + 1)
        else:
            leaf[root] = n_left
        return leaf

    def probs_for(self, users):
        """users x K recommendation probabilities."""
        return self.probs[self.leaf_of(users)]

    def describe(self):
        """Readable leaf conditions, in leaf order."""
        if self.tree.root is None:
            return ["all users"]
        name = lambda i: self.splits[i].name
        r = name(self.tree.root)
        left = [f"NOT {r}"] if self.tree.left is None else [f"NOT {r} AND {name(self.tree.left)}", f"NOT {r} AND NOT {name(self.tree.left)}"]
        right = [r] if self.tree.right is None else [f"{r} AND {name(self.tree.right)}", f"{r} AND NOT {name(self.tree.right)}"]
        return left + right

    def to_json(self, path):
        used = {i for i in (self.tree.root, self.tree.left, self.tree.right) if i is not None}
        data = dict(groups=self.groups, tree=dict(root=self.tree.root, left=self.tree.left, right=self.tree.right),
                    splits={str(i): self.splits[i].to_dict() for i in sorted(used)},
                    leaves=[dict(condition=c, probs={g: max(0.0, round(float(p), 6)) for g, p in zip(self.groups, row)})
                            for c, row in zip(self.describe(), self.probs)],
                    info=self.info)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @staticmethod
    def from_json(path):
        with open(path) as f:
            d = json.load(f)
        n = max([int(i) for i in d["splits"]] + [0]) + 1
        splits = [None] * n
        for i, s in d["splits"].items():
            splits[int(i)] = Split(s["name"], s["feature"], s["op"], s["value"])
        probs = np.array([[leaf["probs"][g] for g in d["groups"]] for leaf in d["leaves"]])
        return Policy(splits, Tree(**d["tree"]), probs, d["groups"], d["info"])


def search(trees, splits, groups, sums, counts, objective, rho, min_leaf_users,
           delta=None, watch_ref=None, tau=None, tables=(0,)):
    """Best feasible tree for one setting.

    sums: {"y_engage"|"y_watch"|"y_hate": PairSums}; objective: which outcome to maximize.
    delta/watch_ref: watch constraint (watch_ref = T-vector V^W_t(pi^W)); tau: hate constraint.
    """
    best = None
    for tree in trees:
        if tree.root is not None and leaf_counts(tree, counts).min() < min_leaf_users:
            continue
        obj = leaf_values(tree, sums[objective])
        watch = hate = watch_min = None
        if delta is not None:
            watch, watch_min = leaf_values(tree, sums["y_watch"]), (1 - delta) * watch_ref
        if tau is not None:
            hate = leaf_values(tree, sums["y_hate"])
        sol = solve_leaves(obj, rho, watch, watch_min, hate, tau, tables)
        if sol is not None and (best is None or sol[1] > best[2] + 1e-12):
            best = (tree, sol[0], sol[1])
    if best is None:
        return None
    return Policy(splits, best[0], best[1], groups)


def table_values(policy, sums):
    """{outcome: T-vector of values} of a policy on every table."""
    return {y: np.einsum("ltk,lk->t", leaf_values(policy.tree, ps), policy.probs) for y, ps in sums.items()}
