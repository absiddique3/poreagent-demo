"""3D lab, shift setting: the fast model starts trained on synthetic sphere packs only; the questions mix new sphere
packs (familiar) and real micro-CT rock (DRP, unfamiliar). Same tools, prompt and wording as in the paper
(tools_3d.Lab3DShift and agent_3d.SYSTEM_3D_SHIFT), minus plot_sample, which wrote local files.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

from features_3d import FEATURE_NAMES_3D as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SHIFT_MODEL = "hist_gbt_leaf5"


def _drp_table():
    df = pd.read_csv(os.path.join(DATA, "samples_3d.csv"))
    tr = df[df.split == "train"].groupby("rock_group", as_index=False).first()
    va = df[(df.split == "val") & (df.dup_of_train == 0)].reset_index(drop=True)
    tr = tr.sort_values("name").reset_index(drop=True)
    tr["sample_id"] = [f"drp3d/train/{i}" for i in range(len(tr))]
    va["sample_id"] = [f"drp3d/val/{i}" for i in range(len(va))]
    t = pd.concat([tr, va], ignore_index=True)
    t["k"] = 10 ** t.log10_k
    return t


def load_table():
    drp = _drp_table()
    drp["subset"] = "drp3d"
    s = pd.read_csv(os.path.join(DATA, "samples_3d_spheres.csv"))
    parts = []
    for split in ["train", "val"]:
        g = s[s.split == split].reset_index(drop=True)
        g["sample_id"] = [f"spheres3d/{split}/{i}" for i in range(len(g))]
        parts.append(g)
    sph = pd.concat(parts, ignore_index=True)
    sph["k"] = 10 ** sph.log10_k
    cols = ["sample_id", "split", "subset", "log10_k", "k"] + F  # file names are left out: they leak the answer
    return pd.concat([drp[cols], sph[cols]], ignore_index=True).set_index("sample_id")


TABLE = load_table()
START_MODEL = joblib.load(os.path.join(DATA, "surrogate_3d_spheres.joblib"))


def _metrics(y, mu, q, unfamiliar):
    err = mu - y
    inside = np.abs(err) <= q
    return dict(n=len(y), r2_log=float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                median_factor_error=float(10 ** np.median(np.abs(err))),
                within_20pct=float(np.mean(np.abs(err) <= np.log10(1.2))),
                coverage_90=float(inside.mean()), flagged_unfamiliar=float(np.mean(unfamiliar)),
                coverage_if_familiar=float(inside[~unfamiliar].mean()) if (~unfamiliar).any() else None)


def _r(d):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}


class Lab3D:
    def __init__(self, budget=20):
        self.df, self.model = TABLE, START_MODEL
        self.budget, self.used = budget, 0
        self.answers = {}

    def _check_id(self, sample_id):
        if sample_id not in self.df.index:
            raise ValueError(f"unknown sample_id '{sample_id}'. Use list_datasets; ids look like 'drp3d/val/0'.")

    def list_datasets(self):
        out = {}
        for (sub, split), g in self.df.groupby(["subset", "split"]):
            out[f"{sub}/{split}"] = dict(n_samples=len(g), id_example=f"{sub}/{split}/0",
                                         porosity_range=[round(g.porosity.min(), 3), round(g.porosity.max(), 3)])
        return dict(datasets=out, rock_types={"spheres3d": "synthetic packs of overlapping spheres",
                                              "drp3d": "3D micro-CT sandstone/carbonate subvolumes (DRP)"},
                    volume_size="rock section about 64-112 x 64 x 64 voxels, flow along the first axis",
                    fast_model_trained_on=self.model.train_on, simulation_budget_left=self.budget - self.used,
                    note="Permeability is in lattice units (voxel^2).")

    def describe_sample(self, sample_id):
        self._check_id(sample_id)
        r = self.df.loc[sample_id]
        return dict(sample_id=sample_id, rock_type=r.subset, geometry_features={f: round(float(r[f]), 4) for f in F})

    def predict_permeability(self, sample_id):
        self._check_id(sample_id)
        p = self.model.predict(self.df.loc[sample_id, F].values.astype(float))
        unfamiliar = bool(p["unfamiliar"][0])
        return dict(sample_id=sample_id, k_predicted=float(f"{p['k'][0]:.4g}"),
                    interval_90=[float(f"{p['k_low'][0]:.4g}"), float(f"{p['k_high'][0]:.4g}")],
                    novelty_score=round(float(p["novelty"][0]), 3),
                    novelty_threshold=round(self.model.novelty_threshold, 3), unfamiliar_rock=unfamiliar,
                    advice=("UNFAMILIAR rock: this geometry is unlike the training data; the interval is NOT "
                            "trustworthy. Consider run_simulation." if unfamiliar else
                            "Familiar rock: the 90% interval is calibrated for rocks like the training set."))

    def run_simulation(self, sample_id):
        self._check_id(sample_id)
        if self.used >= self.budget:
            return dict(error="simulation budget exhausted", budget=self.budget)
        self.used += 1
        return dict(sample_id=sample_id, k_simulated=float(f"{self.df.loc[sample_id, 'k']:.4g}"),
                    method="lattice-Boltzmann (D3Q19, Stokes regime)", simulation_budget_left=self.budget - self.used)

    def check_physics(self, sample_id, k_value):
        self._check_id(sample_id)
        f = self.df.loc[sample_id]
        issues = []
        if not np.isfinite(k_value) or k_value <= 0:
            issues.append("permeability must be a positive finite number")
        if f.connected_fraction == 0:
            issues.append("no inlet-to-outlet fluid path found (18-connected); verify with run_simulation")
        k_max = f.porosity * (2 * f.pore_radius_max) ** 2 / 12  # straight-slit upper bound
        if k_value > k_max:
            issues.append(f"k={k_value:.3g} exceeds the straight-slit upper bound {k_max:.3g} for this geometry")
        return dict(sample_id=sample_id, k_value=k_value, passed=not issues, issues=issues,
                    upper_bound_straight_slits=float(f"{k_max:.4g}"))

    def evaluate_fast_model(self, subset, split="val"):
        if subset not in ("drp3d", "spheres3d"):
            raise ValueError("subset must be 'drp3d' or 'spheres3d'")
        m = self.model
        trained = getattr(m, "train_subset", np.array(["drp3d"] * len(m.train_log10_k)))
        if split == "train" and subset in set(trained):
            sel = trained == subset
            res = _metrics(m.train_log10_k[sel], m.oof_log10_k[sel], m.q, m.oof_novelty[sel] > m.novelty_threshold)
            how = "out-of-fold (cross-validation over rocks), because the model was trained on these rocks"
        elif split in ("train", "val"):
            d = self.df[(self.df.subset == subset) & (self.df.split == split)]
            p = m.predict(d[F].values)
            res = _metrics(d.log10_k.values, p["log10_k"], m.q, p["unfamiliar"])
            how = f"stored simulations of {len(d)} {subset}/{split} rocks (not used to train the current model)"
        else:
            raise ValueError("split must be 'train' or 'val'")
        return _r(res) | dict(subset=subset, split=split, evaluated_on=how, trained_on=m.train_on,
                              note="coverage_90 should be ~0.90 if the intervals are honest")

    def retrain_fast_model(self, subsets):
        from surrogate_3d import Surrogate3D
        subsets = list(subsets)
        if not subsets or any(s not in ("drp3d", "spheres3d") for s in subsets):
            raise ValueError(f"subsets must be from ['spheres3d', 'drp3d'], got {subsets}")
        tr = self.df[self.df.subset.isin(subsets) & (self.df.split == "train")].reset_index()
        self.model = Surrogate3D().fit(tr, SHIFT_MODEL, train_on=" + ".join(f"{s}/train" for s in subsets))
        res = {}
        for s in ["spheres3d", "drp3d"]:
            v = self.df[(self.df.subset == s) & (self.df.split == "val")]
            p = self.model.predict(v[F].values)
            res[f"{s}/val"] = _r(_metrics(v.log10_k.values, p["log10_k"], self.model.q, p["unfamiliar"]))
        return dict(trained_on=self.model.train_on, n_train=len(tr), interval_90_factor=round(10 ** self.model.q, 3),
                    validation=res)

    def report_permeability(self, sample_id, k_value, source, confident):
        self._check_id(sample_id)
        if source not in ("fast_model", "simulation"):
            raise ValueError("source must be 'fast_model' or 'simulation'")
        self.answers[sample_id] = dict(k=float(k_value), source=source, confident=bool(confident))
        return dict(recorded=sample_id, n_reported=len(self.answers))

    def truth(self, sample_id):
        return float(self.df.loc[sample_id, "k"])


PROMPT_3D = """You are PoreAgent, a research assistant for fluid flow in porous media.
You answer questions about the permeability of 3D rock volumes by using your tools; never invent numbers.

How to work:
- Start with cheap tools (describe_sample, predict_permeability, evaluate_fast_model) before expensive ones.
- The fast model's 90% interval is only trustworthy when unfamiliar_rock is false. If it is true, do not report the
  fast prediction as reliable: run_simulation (budget-limited) to get the true value, or say clearly that it is unverified.
- Run check_physics on any permeability you report.
- If the fast model is unreliable for a whole rock type and training data exists, you may retrain_fast_model and
  re-evaluate; report before/after numbers.
- Spend the simulation budget wisely and say how much you used.
- When asked for permeability of specific samples, call report_permeability once per sample before your final answer.

Final answer: short and concrete. Give numbers with units (lattice units, voxel^2), say which values came from the
fast model and which from simulation, state your confidence and why, and list any limitations."""

TOOLS_3D = {
    "list_datasets": ("List the available 3D rock datasets, sample counts, what the fast model was trained on, and "
                      "the simulation budget.", {}),
    "describe_sample": ("Geometric features of one 3D rock volume (porosity, pore sizes, throat size, connectivity). "
                        "Does not reveal permeability.", {"sample_id": "string"}),
    "predict_permeability": ("Fast model (milliseconds): predicted permeability, a calibrated 90% interval, and a novelty "
                             "check that says whether the rock is unfamiliar (then the interval cannot be trusted).",
                             {"sample_id": "string"}),
    "run_simulation": ("Full 3D lattice-Boltzmann flow simulation: the ground-truth permeability. Expensive and limited by "
                       "a budget, so use it only when the fast model cannot be trusted or to verify a claim.",
                       {"sample_id": "string"}),
    "check_physics": ("Physics sanity check of a permeability value against the geometry (positivity, connected flow "
                      "path, straight-slit upper bound).", {"sample_id": "string", "k_value": "number"}),
    "evaluate_fast_model": ("Accuracy and 90%-interval coverage of the fast model on a whole subset split, using stored "
                            "simulations as truth (no budget used). subset: 'drp3d' or 'spheres3d'; split: 'train' or "
                            "'val'.", {"subset": "string", "split": "string"}),
    "retrain_fast_model": ("Retrain the fast model on the train split of the given subsets and report validation metrics "
                           "for every subset. Use when the model is unreliable on a rock type and training data for it "
                           "exists.", {"subsets": "array"}),
    "report_permeability": ("Record your final permeability answer for one sample. source: 'fast_model' or "
                            "'simulation'. confident: true if you would stake the answer on being within about 20% of "
                            "the truth.", {"sample_id": "string", "k_value": "number", "source": "string",
                                           "confident": "boolean"}),
}


if __name__ == "__main__":  # offline self-test, no AI
    lab = Lab3D(3)
    print(json.dumps(lab.list_datasets())[:300])
    for sid in ["spheres3d/val/0", "drp3d/val/0"]:
        p = lab.predict_permeability(sid)
        print(p, lab.check_physics(sid, p["k_predicted"]), lab.run_simulation(sid))
    print(lab.evaluate_fast_model("drp3d", "val"))
    print(lab.retrain_fast_model(["spheres3d", "drp3d"]))
