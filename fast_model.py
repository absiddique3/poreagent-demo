"""The fast model: guesses permeability from 14 geometry numbers in milliseconds.

It also says how sure it is (a 90% range) and whether a rock looks unfamiliar.
On an unfamiliar rock the 90% range cannot be trusted.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

FEATURES = ["porosity", "specific_surface", "kozeny_carman", "inlet_open", "min_layer_open", "mean_layer_open",
            "pore_radius_mean", "pore_radius_p90", "pore_radius_max", "radius2_mean", "throat_radius_min",
            "connected_fraction", "chord_flow_mean", "chord_cross_mean"]


class FastModel:
    def fit(self, train, name):
        # Hold back 20% of the training rocks to measure how wrong the model usually is.
        order = np.random.default_rng(0).permutation(len(train))
        n_check = int(0.2 * len(train))
        check, fit = train.iloc[order[:n_check]], train.iloc[order[n_check:]]

        # 1. The model: boosted trees that predict log10(permeability).
        X = fit[FEATURES].values
        self.trees = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0)
        self.trees.fit(X, fit["log10_k"].values)

        # 2. The 90% range: 90% of held-back errors are smaller than q (split conformal).
        errors = np.abs(check["log10_k"].values - self.trees.predict(check[FEATURES].values))
        n = len(errors)
        self.q = float(np.quantile(errors, min(1.0, np.ceil((n + 1) * 0.9) / n)))

        # 3. Unfamiliar rock: farther from the training rocks than 95% of the held-back rocks are.
        self.scaler = StandardScaler().fit(X)
        self.neighbours = NearestNeighbors(n_neighbors=5).fit(self.scaler.transform(X))
        self.limit = float(np.percentile(self.novelty(check[FEATURES].values), 95))
        self.trained_on = name
        return self

    def novelty(self, X):
        """Mean distance to the 5 most similar training rocks (bigger = more unusual)."""
        dist, _ = self.neighbours.kneighbors(self.scaler.transform(X))
        return dist.mean(axis=1)

    def predict(self, X):
        """Returns log10 k, the novelty score, and whether each rock is unfamiliar."""
        X = np.atleast_2d(X)
        nov = self.novelty(X)
        return self.trees.predict(X), nov, nov > self.limit

    def accuracy(self, rocks):
        """How good is the model on these rocks? (uses their stored true values)"""
        log_k, _, unfamiliar = self.predict(rocks[FEATURES].values)
        err = np.abs(log_k - rocks["log10_k"].values)
        return dict(n=len(rocks),
                    typical_error_factor=round(float(10 ** np.median(err)), 3),  # 1.10 = typically 10% off
                    share_inside_90pct_range=round(float(np.mean(err <= self.q)), 3),  # should be ~0.90
                    share_flagged_unfamiliar=round(float(np.mean(unfamiliar)), 3))
