# PoreAgent: trust the fast model, or run the simulation?

An interactive demo of **PoreAgent**, an LLM agent that decides, sample by sample, when a fast machine-learning
permeability model can be trusted, when to spend a limited flow-simulation budget, and when to retrain the fast model.
It covers 2D pore images and 3D rock volumes.

**What you can do in the app**

| Tab | What it shows | Needs a key? |
|---|---|---|
| Overview | The problem and the results over 13 recorded tasks per setting | no |
| 2D rocks | Any 2D validation image: fast model vs simulation, 90% range, unfamiliar-rock flag | no |
| 3D rocks | Any 3D validation volume (slices + rotatable 3D view), before and after retraining | no |
| Replay recorded agent runs | Real runs from the study's evaluation: every tool call, the agent's notes, each answer checked | no |
| Run the agent live | The agent works on your question in real time | **your own** OpenRouter key |

The live mode never stores the visitor's key: it is used only for that run's requests to OpenRouter.

## Run locally

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # Windows (on macOS/Linux: .venv/bin/pip)
.venv/Scripts/streamlit run app.py
```

## Publish it (Streamlit Community Cloud, free)

1. Create a **public** GitHub repository and upload everything in this folder **except `.venv`**. The `.gitignore` here
   already leaves `.venv` out if you use git.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app** → **Deploy a public app from GitHub**.
3. Pick the repository, branch `main`, main file `app.py`. Under **Advanced settings** choose **Python 3.13**.
   Add **no secrets**: the app does not need any.
4. Click **Deploy**. The first start takes a few minutes; after that the link (for example
   `https://poreagent.streamlit.app`) is permanent and can go on your CV.

Apps on the free plan go to sleep after some days without visitors; the first visitor then clicks
"wake up" and waits about a minute.

## Where everything comes from

- **Data:** Schröder (2025), *Collection of Porous Media Datasets for Permeability Prediction (with Deep Learning)*,
  Mendeley Data V2, doi:10.17632/29m6gyhy2r.2, licensed CC BY 4.0. The demo includes the 2D validation images,
  51 3D validation volumes (rock section, bit-packed), and precomputed geometry features and permeability labels.
- **"Simulation" values** are the dataset's stored lattice-Boltzmann results; the app looks them up instead of
  rerunning a solver. Permeability is in lattice units (voxel²).
- **Recorded runs** (`data/replays.json`) and the scores in `data/headline.json` are parsed from the study's
  evaluation transcripts and result files without any change, except that local file paths are replaced by
  `<local file>`.
- **3D tools and prompt** are the ones used in the study (`lab3d.py`). The **2D live mode** uses a compact version
  of the study's 2D tools (`lab2d.py`), so its numbers differ slightly from the paper's 2D fast model.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0, Schröder (2025).
