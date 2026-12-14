"""3D step 3b: fast 3D permeability model with rock-level (group-aware) calibration and novelty check.

Differences from the 2D surrogate.py, all forced by the DRP data:
* One row per rock. The 8 samples of a rock (4 rotations x forward/reverse) have identical features and
  labels (checked in build_3d_features.py), so they are duplicates, not extra data. 90 training rocks.
* Cross-conformal calibration. A single 20% hold-out would give 18 rocks, too few for a 90% quantile.
  Instead, repeated 5-fold CV over rocks gives an out-of-fold |error| for every rock; the conformal width q
  is the finite-sample 90% quantile of those residuals, and the final model is fit on all 90 rocks.
  (This is the CV+ style; its guarantee is weaker than split conformal: about 1-2*alpha in the worst
  case, about 1-alpha in practice. Stated as such.)
* Novelty: mean distance to the 5 nearest training rocks (standardised features); the threshold is the
  95th percentile of the same distance measured out of fold.
* Model choice by rock-level CV on train only; the 22 clean validation rocks are used once, at the end.
Outputs: data/surrogate_3d.joblib, outputs/3d/surrogate_3d_report.md
Usage: python surrogate_3d.py
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features_3d import FEATURE_NAMES_3D as F

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "data", "surrogate_3d.joblib")
REPORT = os.path.join(HERE, "outputs", "3d", "surrogate_3d_report.md")
ALPHA, NOV_PCT, KNN, REPEATS, FOLDS = 0.10, 95, 5, 5, 5


class KCOnly:
    """Baseline: log10 k = a + b*log10(Kozeny-Carman)."""
    def fit(self, X, y):
        self.i = F.index("kozeny_carman")
        self.m = LinearRegression().fit(np.log10(X[:, [self.i]]), y)
        return self

    def predict(self, X):
        return self.m.predict(np.log10(X[:, [self.i]]))


def _logX(X):
    X = np.array(X, dtype=float)
    for c in ["kozeny_carman", "specific_surface", "radius2_mean"]:
        X[:, F.index(c)] = np.log10(np.maximum(X[:, F.index(c)], 1e-12))
    return X


class LogRidge:
    def fit(self, X, y):
        self.m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(_logX(X), y)
        return self

    def predict(self, X):
        return self.m.predict(_logX(X))


CANDIDATES = {
    "kozeny_carman_only": lambda s: KCOnly(),
    "ridge_log_features": lambda s: LogRidge(),
    "hist_gbt_leaf5": lambda s: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=5, random_state=s),
    "random_forest": lambda s: RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=s, n_jobs=-1),
}


def metrics(y, mu, q=None, unfamiliar=None):
    err = mu - y
    out = dict(n=len(y), r2_log=1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum(),
               median_factor=float(10 ** np.median(np.abs(err))), w20=float(np.mean(np.abs(err) <= np.log10(1.2))),
               w50=float(np.mean(np.abs(err) <= np.log10(1.5))))
    if q is not None:
        inside = np.abs(err) <= q
        out["coverage_90"] = float(inside.mean())
        if unfamiliar is not None:
            out["flagged"] = float(unfamiliar.mean())
            out["coverage_if_familiar"] = float(inside[~unfamiliar].mean()) if (~unfamiliar).any() else np.nan
    return out


def oof(make, X, y, seed):
    """Out-of-fold predictions and novelty distances, rocks are the units (one row per rock)."""
    mu, nov = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in KFold(FOLDS, shuffle=True, random_state=seed).split(X):
        m = make(seed).fit(X[tr], y[tr])
        mu[te] = m.predict(X[te])
        sc = StandardScaler().fit(X[tr])
        nov[te] = NearestNeighbors(n_neighbors=KNN).fit(sc.transform(X[tr])).kneighbors(sc.transform(X[te]))[0].mean(1)
    return mu, nov


def conformal_q(res):
    n = len(res)
    return float(np.quantile(res, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)))


class Surrogate3D:
    def fit(self, rocks, model_name, seed=0, train_on=None):
        X, y = rocks[F].values, rocks["log10_k"].values
        res, novs, mus = [], [], []
        for r in range(REPEATS):
            mu, nov = oof(CANDIDATES[model_name], X, y, seed + r)
            res.append(np.abs(mu - y)); novs.append(nov); mus.append(mu)
        # out-of-fold predictions per training rock (median over repeats), used by evaluate_fast_model("train")
        self.oof_log10_k, self.oof_novelty = np.median(mus, axis=0), np.median(novs, axis=0)
        self.train_log10_k = y
        self.train_subset = rocks["subset"].values if "subset" in rocks else np.array(["drp3d"] * len(y))
        # one residual per rock: the median over the CV repeats (so each rock counts once)
        self.q = conformal_q(np.median(res, axis=0))
        self.novelty_threshold = float(np.percentile(np.median(novs, axis=0), NOV_PCT))
        self.model = CANDIDATES[model_name](seed).fit(X, y)
        self.scaler = StandardScaler().fit(X)
        self.nn = NearestNeighbors(n_neighbors=KNN).fit(self.scaler.transform(X))
        self.model_name, self.n_rocks = model_name, len(y)
        self.feature_ranges = {f: (float(rocks[f].min()), float(rocks[f].max())) for f in F}
        self.train_on = train_on or f"drp3d/train ({len(y)} rocks)"
        return self

    def predict(self, X):
        X = np.atleast_2d(X)
        mu = self.model.predict(X)
        nov = self.nn.kneighbors(self.scaler.transform(X))[0].mean(1)
        return dict(log10_k=mu, k=10 ** mu, k_low=10 ** (mu - self.q), k_high=10 ** (mu + self.q),
                    novelty=nov, unfamiliar=nov > self.novelty_threshold)


def main():
    from surrogate_3d import Surrogate3D as S3  # pickle under the module name
    df = pd.read_csv(os.path.join(HERE, "data", "samples_3d.csv"))
    train = df[df.split == "train"].groupby("rock_group", as_index=False).first()
    val = df[(df.split == "val") & (df.dup_of_train == 0)]
    assert len(train) == 90 and len(val) == 22 and not set(train.rock_group) & set(val.rock_group)
    X, y = train[F].values, train["log10_k"].values
    lines = ["# 3D DRP fast model: report\n", f"Train: {len(train)} rocks (one row per rock). Held-out test: {len(val)} clean validation rocks.\n",
             f"## Model selection: repeated {FOLDS}-fold CV over rocks ({REPEATS} repeats), train only\n",
             "| Model | R² (log k) | median factor error | within 1.2× | within 1.5× |", "|---|---|---|---|---|"]
    cv = {}
    for name, make in CANDIDATES.items():
        ms = [metrics(y, oof(make, X, y, r)[0]) for r in range(REPEATS)]
        cv[name] = {k: np.mean([m[k] for m in ms]) for k in ms[0]}
        c = cv[name]
        lines.append(f"| {name} | {c['r2_log']:.3f} | {c['median_factor']:.3f} | {c['w20'] * 100:.1f}% | {c['w50'] * 100:.1f}% |")
    best = max(cv, key=lambda k: cv[k]["w20"])
    lines.append(f"\nChosen by CV within-1.2× (W20, the paper's main metric): **{best}**.\n")
    sur = S3().fit(train, best)
    joblib.dump(sur, MODEL_PATH)
    lines.append(f"Cross-conformal 90% interval: ×/÷ {10 ** sur.q:.2f}; novelty threshold {sur.novelty_threshold:.3f}.\n")
    lines += ["## Held-out test: 22 clean validation rocks (used once)\n",
              "| Model | R² (log k) | median factor error | within 1.2× | within 1.5× | 90% coverage | flagged unfamiliar | coverage if familiar |",
              "|---|---|---|---|---|---|---|---|"]
    for name in CANDIDATES:
        s = sur if name == best else S3().fit(train, name)
        p = s.predict(val[F].values)
        m = metrics(val["log10_k"].values, p["log10_k"], s.q, p["unfamiliar"])
        lines.append(f"| {name}{' (chosen)' if name == best else ''} | {m['r2_log']:.3f} | {m['median_factor']:.3f} | {m['w20'] * 100:.1f}% | "
                     f"{m['w50'] * 100:.1f}% | {m['coverage_90'] * 100:.1f}% | {m['flagged'] * 100:.1f}% | {m['coverage_if_familiar'] * 100:.1f}% |")
    p = sur.predict(val[F].values)
    lines += ["\n## Per-rock test predictions (chosen model)\n", "| rock | true k | predicted k | factor | inside 90% | unfamiliar |", "|---|---|---|---|---|---|"]
    for (_, r), mu, un in zip(val.iterrows(), p["log10_k"], p["unfamiliar"]):
        f = 10 ** abs(mu - r.log10_k)
        lines.append(f"| {r['name']} | {10 ** r.log10_k:.4g} | {10 ** mu:.4g} | {f:.2f} | {'yes' if abs(mu - r.log10_k) <= sur.q else 'no'} | {'yes' if un else 'no'} |")
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
