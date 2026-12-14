"""2D lab: the tools the agent may use on 2D pore images. Plain Python, no AI in this file.

Rock ids look like "rocks/val/3" (family/split/number); families are smooth, rough and rocks.
The fast model starts out trained on "smooth" only, so it is poor on rough and rocks, and the agent has to notice.
This is a compact version of the paper's 2D tool set (same idea, fewer tools).
"""
import os

import pandas as pd

from fast_model import FEATURES, FastModel

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = pd.read_csv(os.path.join(HERE, "data", "samples.csv")).set_index("sample_id")
FAMILIES = sorted(DATA.subset.unique())
START_MODEL = FastModel().fit(DATA[(DATA.subset == "smooth") & (DATA.split == "train")], "smooth")


class Lab2D:
    def __init__(self, budget=20):
        self.model = START_MODEL  # every new question starts from the original model
        self.budget, self.used = budget, 0
        self.answers = {}

    def _rock(self, sample_id):
        if sample_id not in DATA.index:
            raise ValueError(f"unknown id {sample_id!r}; ids look like 'rough/val/0'")
        return DATA.loc[sample_id]

    def list_data(self):
        counts = DATA.groupby(["subset", "split"]).size()
        return dict(rocks={f"{f}/{s}": int(n) for (f, s), n in counts.items()},
                    id_example="rocks/val/3", fast_model_trained_on=self.model.trained_on,
                    simulations_left=self.budget - self.used, units="lattice units (voxel^2)")

    def predict(self, sample_id):
        rock = self._rock(sample_id)
        log_k, nov, unfamiliar = self.model.predict(rock[FEATURES].values.astype(float))
        k, f = 10 ** log_k[0], 10 ** self.model.q
        return dict(sample_id=sample_id, k=round(k, 4), range_90=[round(k / f, 4), round(k * f, 4)],
                    novelty=round(float(nov[0]), 3), unfamiliar_rock=bool(unfamiliar[0]),
                    advice="UNFAMILIAR: do not trust the range; consider simulate" if unfamiliar[0] else "familiar rock")

    def simulate(self, sample_id):
        # The dataset already holds the full flow-simulation result, so it is looked up, not rerun.
        rock = self._rock(sample_id)
        if self.used >= self.budget:
            return dict(error="simulation budget used up")
        self.used += 1
        return dict(sample_id=sample_id, k_true=round(float(rock.k), 4), simulations_left=self.budget - self.used)

    def check_physics(self, sample_id, k):
        rock = self._rock(sample_id)
        k_max = rock.porosity * (2 * rock.pore_radius_max) ** 2 / 12  # straight channel as wide as the largest pore
        problems = []
        if not k > 0:
            problems.append("permeability must be positive")
        if rock.connected_fraction == 0:
            problems.append("no connected flow path found; verify with simulate")
        if k > k_max:
            problems.append(f"k is above the physical upper bound {k_max:.3g}")
        return dict(passed=not problems, problems=problems, upper_bound=round(float(k_max), 4))

    def test_model(self, family):
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        return dict(family=family, trained_on=self.model.trained_on,
                    **self.model.accuracy(DATA[(DATA.subset == family) & (DATA.split == "val")]))

    def retrain(self, families):
        families = [families] if isinstance(families, str) else list(dict.fromkeys(families))
        if not families or any(f not in FAMILIES for f in families):
            raise ValueError(f"families must be from {FAMILIES}")
        train = DATA[DATA.subset.isin(families) & (DATA.split == "train")]
        self.model = FastModel().fit(train, "+".join(families))
        return dict(trained_on=self.model.trained_on, accuracy={f: self.test_model(f) for f in FAMILIES})

    def report(self, sample_id, k, source, confident):
        self._rock(sample_id)
        self.answers[sample_id] = dict(k=float(k), source=source, confident=bool(confident))
        return dict(recorded=sample_id)

    def truth(self, sample_id):
        return float(DATA.loc[sample_id, "k"])


PROMPT_2D = """You are PoreAgent. You answer questions about the permeability of 2D pore images using your tools only;
never invent numbers.
- Start with cheap tools (predict, test_model) before simulate, which is expensive and limited.
- The fast model's 90% range is only trustworthy when unfamiliar_rock is false. Otherwise simulate, or say the value
  is unverified.
- Run check_physics on every value you report.
- If the fast model is poor on a whole family, you may retrain it and test it again.
- Call report once per sample you were asked about, then give a short final answer: values with units, where each
  came from (fast model or simulation), and how confident you are and why."""

TOOLS_2D = {
    "list_data": ("List the rock families, what the fast model was trained on, and simulations left.", {}),
    "predict": ("Fast model (milliseconds): permeability, a 90% range, and whether the rock is unfamiliar.",
                {"sample_id": "string"}),
    "simulate": ("Full flow simulation: the true permeability. Expensive; uses one unit of the budget.",
                 {"sample_id": "string"}),
    "check_physics": ("Physics sanity check of a permeability value for a rock.", {"sample_id": "string", "k": "number"}),
    "test_model": ("Accuracy of the fast model on a whole family (smooth, rough or rocks). No budget used.",
                   {"family": "string"}),
    "retrain": ("Retrain the fast model on the training rocks of the given families; reports accuracy on every family.",
                {"families": "array"}),
    "report": ("Record your final answer for one sample. source is 'fast_model' or 'simulation'.",
               {"sample_id": "string", "k": "number", "source": "string", "confident": "boolean"}),
}
