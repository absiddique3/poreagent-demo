"""PoreAgent web demo: when can a fast permeability model be trusted, and when should you run the simulation?

    streamlit run app.py

Free parts (no key needed): look at 2D and 3D rocks, see how the fast model does, and replay real recorded agent runs.
Live part: visitors paste their OWN OpenRouter key; it is used for their requests only and never stored.
"""
import json
import os
import re

import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# ---- edit these two lines for your CV ----
AUTHOR = "Abu Bakker Siddique"
PAPER = "Paper: coming soon"  # e.g. "[Paper (KDD 2027)](https://...)" once it is public

st.set_page_config(page_title="PoreAgent: trust the fast model or simulate?", page_icon="🪨", layout="wide")


# ======================================================================= helpers
@st.cache_data
def headline():
    return json.load(open(os.path.join(DATA, "headline.json"), encoding="utf-8"))


@st.cache_data
def replays():
    return json.load(open(os.path.join(DATA, "replays.json"), encoding="utf-8"))


@st.cache_data
def image2d(family, i):
    solid = np.load(os.path.join(DATA, "images_2d", f"geometry_{family}_val.npz"))["solid"][i]
    return np.where(solid, 0, 255).astype(np.uint8)


@st.cache_data
def volume3d(sample_id):
    z = np.load(os.path.join(DATA, "volumes_3d.npz"))
    key = sample_id.replace("/", "__")
    shape = tuple(z[key + "__shape"])
    return np.unpackbits(z[key + "__bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)


@st.cache_resource
def labs2d():
    from lab2d import Lab2D, FAMILIES
    retrained = Lab2D()
    retrained.retrain(FAMILIES)
    return {"original (trained on smooth only)": Lab2D(), "retrained (all three families)": retrained}


@st.cache_resource
def labs3d():
    from lab3d import Lab3D
    retrained = Lab3D()
    retrained.retrain_fast_model(["spheres3d", "drp3d"])
    return {"original (trained on sphere packs only)": Lab3D(), "retrained (sphere packs + real rock)": retrained}


def factor(a, b):
    return max(a / b, b / a) if a > 0 and b > 0 else float("inf")


def big(img, n):
    """Nearest-neighbour upscaling so small voxel slices stay sharp."""
    return np.kron(img, np.ones((n, n), dtype=img.dtype))


def md(text):
    """Model answers use \\( \\) for maths; Streamlit wants $ $."""
    return re.sub(r"\\\((.*?)\\\)", r"$\1$", text).replace("\\[", "$$").replace("\\]", "$$")


def score_table(rows):
    df = pd.DataFrame(rows)
    return st.dataframe(df, hide_index=True, width="stretch")


def answers_table(answers):
    rows = []
    for a in answers:
        ok = bool(a["within20"])
        rows.append({"sample": a["sample_id"],
                     "agent's value": None if a["k"] is None else round(a["k"], 4),
                     "from": a["source"] or "(not reported)", "agent confident?": a["confident"],
                     "simulation (truth)": round(a["k_true"], 4), "within 20%?": "✅" if ok else "❌",
                     "verdict": "confidently WRONG" if a["conf_wrong"] else ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


KEY_TOOLS = {"evaluate_fast_model", "retrain_fast_model", "run_simulation", "test_model", "retrain", "simulate",
             "check_physics"}

# ======================================================================= header
st.title("PoreAgent: trust the fast model, or run the simulation?")
st.markdown(
    "Computing rock **permeability** from a pore image with a flow simulation takes minutes to hours. "
    "A machine-learning *fast model* answers in milliseconds, but it can be **confidently wrong** on rocks unlike "
    "its training data. PoreAgent is an LLM agent that decides, sample by sample, when the fast model can be trusted, "
    "when to spend a limited simulation budget, and when to retrain the fast model.")
st.caption(f"By {AUTHOR} · {PAPER} · Data: Schröder (2025), *Collection of Porous Media Datasets for Permeability "
           "Prediction (with Deep Learning)*, Mendeley Data V2, "
           "[doi:10.17632/29m6gyhy2r.2](https://doi.org/10.17632/29m6gyhy2r.2), CC BY 4.0. "
           "Permeability is in lattice units (voxel²); 'simulation' values are the dataset's stored "
           "lattice-Boltzmann results, looked up rather than rerun.")

tabs = st.tabs(["Overview", "2D rocks", "3D rocks", "Replay recorded agent runs", "Run the agent live (your key)"])

# ======================================================================= overview
with tabs[0]:
    st.subheader("The problem in one picture")
    c1, c2, c3 = st.columns(3)
    c1.image(big(image2d("smooth", 0), 1), caption="smooth: the family the 2D fast model was trained on", width=200)
    c2.image(big(image2d("rough", 7), 1), caption="rough: new to the fast model", width=200)
    c3.image(big(image2d("rocks", 3), 1), caption="rocks: new to the fast model", width=200)
    st.markdown(
        "Trained on *smooth* shapes, the fast model's 90% uncertainty range holds there, but on *rough* and *rocks* it "
        "covers the truth only about 10% of the time, while still looking precise. In 3D the same happens when a "
        "model trained on synthetic sphere packs meets real micro-CT rock.")

    st.subheader("Results over 13 recorded tasks (each: 9–12 samples and a small simulation budget)")
    st.caption("Within 20% = share of answers within a factor 1.2 of the simulation. Confidently wrong = the answer "
               "was marked trustworthy but was off by more than 20%. Scored from the recorded results files.")
    H = headline()
    for key in ["2d_claude", "2d_gpt", "3d_shift_gpt"]:
        h = H[key]
        rows = [dict(method="🤖 LLM agent", **{"within 20%": f"{h['agent']['w20']}%",
                                                "confidently wrong": f"{h['agent']['cw']}%",
                                                "simulations": h['agent']['sims']})]
        for name, b in h["baselines"].items():
            rows.append(dict(method=name, **{"within 20%": f"{b['w20']}%", "confidently wrong": f"{b['cw']}%",
                                             "simulations": b["sims"]}))
        st.markdown(f"**{h['label']}**")
        score_table(rows)
    st.info(
        "**The honest headline.** The agents clearly beat using the fast model alone and the simple rule "
        "\"simulate whatever looks unfamiliar\": they learned to *check the fast model on a whole rock type and "
        "retrain it*. But a short fixed policy written down from the agents' behaviour (\"distilled policy\": retrain, "
        "then trust only rock types that test well) did statistically as well. The agent's value is in finding the "
        "policy; once found, it can run without an LLM.")

# ======================================================================= 2D
with tabs[1]:
    from lab2d import DATA as D2, FAMILIES
    c1, c2 = st.columns([1, 2])
    family = c1.radio("Rock family", ["smooth", "rough", "rocks"], horizontal=True, key="fam2d")
    n = int(((D2.subset == family) & (D2.split == "val")).sum())
    i = c1.slider("Sample number", 0, n - 1, 3 if family == "rocks" else 0, key="i2d")
    which = c1.radio("Fast model", list(labs2d()), key="m2d")
    sid = f"{family}/val/{i}"
    c1.image(image2d(family, i), caption=f"{sid}: black = solid, white = pore space; flow runs top to bottom",
             width=240)
    c1.caption("The empty bands at the top and bottom are the simulation's inlet and outlet zones.")
    lab = labs2d()[which]
    p, truth = lab.predict(sid), lab.truth(sid)
    inside = p["range_90"][0] <= truth <= p["range_90"][1]
    c2.subheader(sid)
    m1, m2, m3 = c2.columns(3)
    m1.metric("Fast model", f"{p['k']:.3g}")
    m2.metric("Simulation (truth)", f"{truth:.3g}")
    m3.metric("Off by a factor of", f"{factor(p['k'], truth):.2f}")
    c2.write(f"90% range: **{p['range_90'][0]:.3g} – {p['range_90'][1]:.3g}** → the truth is "
             f"**{'inside' if inside else 'OUTSIDE'}** it.")
    if p["unfamiliar_rock"]:
        c2.error(f"Flagged UNFAMILIAR (novelty {p['novelty']}): don't trust the range, simulate instead.")
    else:
        c2.success(f"Familiar rock (novelty {p['novelty']}): the 90% range is meant to hold here.")
    acc = pd.DataFrame({f: lab.test_model(f) for f in FAMILIES}).T.drop(columns=["family", "trained_on"])
    c2.markdown("**This fast model on all validation rocks**")
    c2.dataframe(acc.rename(columns={"n": "rocks", "typical_error_factor": "typical error (×)",
                                     "share_inside_90pct_range": "inside 90% range (should be ~0.9)",
                                     "share_flagged_unfamiliar": "flagged unfamiliar"}), width="stretch")

# ======================================================================= 3D
with tabs[2]:
    from lab3d import TABLE as D3
    c1, c2 = st.columns([1, 1])
    sub = c1.radio("Rock type", ["drp3d (real micro-CT rock)", "spheres3d (synthetic sphere pack)"],
                   horizontal=True, key="sub3d").split()[0]
    n = int(((D3.subset == sub) & (D3.split == "val")).sum())
    i = c1.slider("Validation sample", 0, n - 1, 8 if sub == "drp3d" else 0, key="i3d")  # drp3d/val/8: off ×19
    sid = f"{sub}/val/{i}"
    vol = volume3d(sid)
    a, b, c = vol.shape
    c1.markdown(f"**{sid}** · {a}×{b}×{c} voxels · porosity {1 - vol.mean():.2f} · flow along the first axis")
    s1, s2, s3 = c1.columns(3)
    s1.image(big(np.where(vol[:, :, c // 2], 0, 255).astype(np.uint8), 3), caption="along flow", width="stretch")
    s2.image(big(np.where(vol[:, b // 2, :], 0, 255).astype(np.uint8), 3), caption="along flow (rotated)",
             width="stretch")
    s3.image(big(np.where(vol[a // 2], 0, 255).astype(np.uint8), 3), caption="cross-section", width="stretch")
    c1.caption("Black = solid, white = pore space.")

    if c1.toggle("Show interactive 3D view (drag to rotate)", value=True):
        import plotly.graph_objects as go
        v = vol[: a - a % 2, : b - b % 2, : c - c % 2].astype(np.float32)
        v = v.reshape(v.shape[0] // 2, 2, v.shape[1] // 2, 2, v.shape[2] // 2, 2).mean(axis=(1, 3, 5))
        X, Y, Z = np.mgrid[0:v.shape[0], 0:v.shape[1], 0:v.shape[2]]
        fig = go.Figure(go.Isosurface(x=X.ravel(), y=Y.ravel(), z=Z.ravel(), value=v.ravel(), isomin=0.5,
                                      isomax=1.0, surface_count=1, colorscale=[[0, "#8c6d4f"], [1, "#8c6d4f"]],
                                      showscale=False, caps=dict(x_show=True, y_show=True, z_show=True),
                                      lighting=dict(ambient=0.5, diffuse=0.8, specular=0.2)))
        fig.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0),
                          scene=dict(xaxis_title="flow →", yaxis_title="", zaxis_title="", aspectmode="data"))
        c2.plotly_chart(fig, width="stretch")
        c2.caption("Rock grains (brown), shown at half resolution.")

    which = c2.radio("Fast model", list(labs3d()), key="m3d")
    lab = labs3d()[which]
    p, truth = lab.predict_permeability(sid), lab.truth(sid)
    lo, hi = p["interval_90"]
    m1, m2, m3 = c2.columns(3)
    m1.metric("Fast model", f"{p['k_predicted']:.3g}")
    m2.metric("Simulation (truth)", f"{truth:.3g}")
    m3.metric("Off by a factor of", f"{factor(p['k_predicted'], truth):.2f}")
    c2.write(f"90% range: **{lo:.3g} – {hi:.3g}** → the truth is **{'inside' if lo <= truth <= hi else 'OUTSIDE'}** it.")
    if p["unfamiliar_rock"]:
        c2.error(f"Flagged UNFAMILIAR (novelty {p['novelty_score']} vs threshold {p['novelty_threshold']}).")
    else:
        c2.success(f"Familiar rock (novelty {p['novelty_score']} vs threshold {p['novelty_threshold']}).")
    ev = pd.DataFrame({s: lab.evaluate_fast_model(s, "val") for s in ["spheres3d", "drp3d"]}).T
    c2.dataframe(ev[["n", "median_factor_error", "within_20pct", "coverage_90", "flagged_unfamiliar"]]
                 .rename(columns={"median_factor_error": "typical error (×)", "within_20pct": "within 20%",
                                  "coverage_90": "inside 90% range", "flagged_unfamiliar": "flagged unfamiliar"}),
                 width="stretch")

# ======================================================================= replay
with tabs[3]:
    R = replays()
    st.markdown("These are **real recorded runs** from the study's evaluation (no new AI calls): every tool call, "
                "the agent's own notes, its final answer, and each answer checked against the simulation.")
    run_key = st.selectbox("Recorded run", list(R), format_func=lambda k: R[k]["label"])
    run = R[run_key]

    def task_label(j):
        t = run["tasks"][j]
        s = t["score"]
        return (f"Task {j + 1}: {s['n']} samples, budget {t['budget']} simulations · agent "
                f"{round(s['w20'] * s['n'] / 100)}/{s['n']} within 20%")

    j = st.selectbox("Task", range(len(run["tasks"])), format_func=task_label)
    t = run["tasks"][j]
    st.markdown(f"**Question given to the agent:** {t['question']}")
    rows = [dict(method="🤖 LLM agent", **{"within 20%": f"{t['score']['w20']}%",
                                            "confidently wrong": f"{t['score']['cw']}%",
                                            "simulations": t["score"]["sims"]})]
    rows += [dict(method=k, **{"within 20%": f"{v['w20']}%", "confidently wrong": f"{v['cw']}%",
                               "simulations": v["sims"]}) for k, v in t["baselines"].items()]
    score_table(rows)

    st.markdown("#### What the agent did")
    key_only = st.toggle("Key steps only (model checks, retraining, simulations, physics checks, notes)", value=True)
    tool_steps = [s for s in t["steps"] if s["kind"] == "tool"]
    counts = pd.Series([s["name"] for s in tool_steps]).value_counts()
    st.caption(f"{len(tool_steps)} tool calls in total: " + ", ".join(f"{k} ×{v}" for k, v in counts.items()))
    with st.container(height=520):
        for n_, s in enumerate(t["steps"], 1):
            if s["kind"] == "tool":
                if key_only and s["name"] not in KEY_TOOLS:
                    continue
                st.markdown(f"**{n_}. 🔧 `{s['call']}`**")
                st.code(s["result"][:700] + ("…" if len(s["result"]) > 700 else ""), language="json", wrap_lines=True)
            elif s["kind"] == "reasoning":
                st.markdown(f"{n_}. 💭 *{s['text'][:600]}*")
            else:
                st.markdown(f"{n_}. 💬 {md(s['text'][:600])}")

    st.markdown("#### Every answer, checked against the simulation")
    answers_table(t["answers"])
    with st.expander("The agent's final answer (as written)"):
        st.markdown(md(t["answer"]))
    cost = f" · LLM cost ${t['cost_usd']:.3f}" if t.get("cost_usd") else ""
    st.caption(f"Simulations used {t['sims_used']}/{t['budget']}{cost}.")

# ======================================================================= live
with tabs[4]:
    st.markdown(
        "Watch the agent work on a new question. This calls a real LLM through "
        "[OpenRouter](https://openrouter.ai), so it needs **your own OpenRouter API key** "
        "(a run usually costs about US$0.01–0.10).")
    st.warning("Your key is used only to send this run's requests to OpenRouter. It is not stored, logged or "
               "shown, and it is forgotten when you close the page. Use a key with a low credit limit.")
    setting = st.radio("Setting", ["2D pore images", "3D rock volumes (fast model trained on sphere packs)"],
                       horizontal=True)
    if setting.startswith("2D"):
        from lab2d import Lab2D, PROMPT_2D as PROMPT, TOOLS_2D as TOOLS
        examples = {
            "One unfamiliar rock": ("What is the permeability of rocks/val/3? Can I trust it?", 20),
            "Six samples, 2 simulations": (
                "Give me the permeability of each of these 6 samples: smooth/val/1, smooth/val/2, rough/val/3, "
                "rough/val/4, rocks/val/5, rocks/val/6. You only have a budget of 2 simulations, so use them where "
                "they matter most. Report every sample and say which values I can trust.", 2)}
        make_lab = Lab2D
        st.caption("2D uses a compact version of the study's tools (same idea, fewer tools).")
    else:
        from lab3d import Lab3D, PROMPT_3D as PROMPT, TOOLS_3D as TOOLS
        examples = {
            "Mixed batch, 3 simulations": (
                "Give me the permeability of each of these 6 rock samples: spheres3d/val/3, drp3d/val/4, "
                "drp3d/val/10, spheres3d/val/8, drp3d/val/15, drp3d/val/20. You only have a budget of 3 simulations, "
                "so use them where they matter most. Report every sample and say which values I can trust.", 3),
            "One real rock": ("What is the permeability of drp3d/val/5? Can I trust it?", 20)}
        make_lab = Lab3D
        st.caption("3D uses the study's exact tools and instructions.")
    pick = st.selectbox("Start from an example", list(examples))
    question = st.text_area("Question", examples[pick][0], height=100)
    c1, c2, c3 = st.columns([1, 2, 2])
    budget = c1.number_input("Simulation budget", 0, 20, examples[pick][1])
    model = c2.text_input("Model (any OpenRouter model id with tool calling)", "openai/gpt-5.6-terra")
    key = c3.text_input("Your OpenRouter API key", type="password", placeholder="sk-or-…")
    if st.button("Run the agent", type="primary", disabled=not key.strip()):
        from agent_live import ask
        lab = make_lab(int(budget))
        box = st.status("The agent is working…", expanded=True)

        def on_step(name, args, result):
            box.markdown(f"🔧 **{name}**(`{args}`)")
            box.code(result[:500] + ("…" if len(result) > 500 else ""), language="json", wrap_lines=True)

        try:
            res = ask(question, lab, PROMPT, TOOLS, model.strip(), key.strip(), on_step=on_step)
        except Exception as e:  # never echo the key; OpenRouter errors do not contain it
            box.update(label="Stopped with an error", state="error")
            if "401" in str(e) or "Authentication" in type(e).__name__:
                st.error("OpenRouter did not accept this key. Check it at openrouter.ai → Keys.")
            elif "402" in str(e):
                st.error("This OpenRouter key has no credit left.")
            else:
                st.error(f"{type(e).__name__}: {str(e)[:300]}")
        else:
            box.update(label=f"Done: {len(res['steps'])} tool calls, {lab.used}/{lab.budget} simulations, "
                             f"cost ${res['cost']:.4f}", state="complete")
            st.markdown(md(res["answer"]))
            rows = []
            for s_id, a in lab.answers.items():
                tr = lab.truth(s_id)
                ok = factor(a["k"], tr) <= 1.2
                rows.append(dict(sample_id=s_id, k=a["k"], source=a["source"], confident=a["confident"], k_true=tr,
                                 within20=ok, conf_wrong=a["confident"] and not ok))
            if rows:
                st.markdown("**Checked against the stored simulations**")
                answers_table(rows)
        finally:
            key = None
