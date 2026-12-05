"""Recompute the paper's summary numbers and redraw its three result figures
from the result files in ../results.

Usage (from the repository root):
    pip install matplotlib numpy scipy
    python figures/make_figures_and_tables.py

Prints the 3-epoch mean +- std table (Table III), the cost totals, the paired
t-tests (forward vs. reverse KL) and the entropy correlation, and writes
quality_cost.pdf, dev_curves.pdf and entropy.pdf into figures/.
"""
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")


def load(run):
    path = os.path.join(RES, f"run_{run}", f"results_{run}.json")
    if not os.path.exists(path):  # fall back to searching the whole repository
        import glob
        path = glob.glob(os.path.join(ROOT, "**", f"results_{run}.json"), recursive=True)[0]
    with open(path) as f:
        return json.load(f)["jobs"]


A, B, C, D, E = (load(r) for r in "ABCDE")
S2, S3, L1, L2, L3 = (load(r) for r in ["S2", "S3", "L1", "L2", "L3"])

# Seed-10 copy of each 3-epoch student: runs A/B (v1 code) and D (stored top-20)
SEED10 = {"sft": A["sft"], "seqkd": A["seqkd"], "kd_fkl": B["kd_fkl"], "kd_rkl": B["kd_rkl"],
          "kd_fkl_top20s": D["kd_fkl_top20s"], "kd_rkl_top20s": D["kd_rkl_top20s"]}
STUDENTS = ["sft", "seqkd", "kd_fkl", "kd_rkl", "kd_fkl_top20s", "kd_rkl_top20s"]
NAMES = {"sft": "SFT", "seqkd": "SeqKD", "kd_fkl": "FKL", "kd_rkl": "RKL",
         "kd_fkl_top20s": "FKL-top20", "kd_rkl_top20s": "RKL-top20"}
GEN_MIN = 6757.3 / 60  # one-time SeqKD teacher generation (run A)
STORE_MIN = st.mean(S["topk_store"]["store"]["minutes"] for S in (D, S2, S3))


def ev(job, split, metric):
    return job["eval"][split][metric]


def runs(student):
    return [SEED10[student], S2[student], S3[student]]


# ---------------- Table III: 3 epochs, mean +- std over seeds 10, 20, 30
teacher = A["teacher_eval"]["eval"]
print(f"Teacher: Dolly greedy {teacher['dolly_test']['rougeL_greedy']}, sampled {teacher['dolly_test']['rougeL_sampled']}, "
      f"Self-Inst greedy {teacher['selfinst']['rougeL_greedy']}, sampled {teacher['selfinst']['rougeL_sampled']}, "
      f"entropy {D['teacher_entropy']['entropy_dolly_test']['entropy_nats']}")
print(f"\n{'Student':<10} {'Dolly G':>12} {'Dolly S':>12} {'SI G':>12} {'SI S':>12} {'Entropy':>8} {'Train min':>9}")
summary = {}
for s in STUDENTS:
    rs = runs(s)
    row = {}
    for key, split, metric in [("dG", "dolly_test", "rougeL_greedy"), ("dS", "dolly_test", "rougeL_sampled"),
                               ("siG", "selfinst", "rougeL_greedy"), ("siS", "selfinst", "rougeL_sampled")]:
        v = [ev(r, split, metric) for r in rs]
        row[key] = (st.mean(v), st.stdev(v))
    ent = [r["eval"]["entropy_dolly_test"]["entropy_nats"] for r in rs if "entropy_dolly_test" in r["eval"]]
    row["ent"] = st.mean(ent)
    row["min"] = st.mean(r["cost"]["train_minutes"] for r in rs)
    summary[s] = row
    f = lambda t: f"{t[0]:.1f}+-{t[1]:.1f}"
    print(f"{NAMES[s]:<10} {f(row['dG']):>12} {f(row['dS']):>12} {f(row['siG']):>12} {f(row['siS']):>12} "
          f"{row['ent']:>8.2f} {row['min']:>9.1f}")
print(f"\nStore build time (mean of 3): {STORE_MIN:.1f} min; SeqKD generation: {GEN_MIN:.1f} min")

# ---------------- Paired tests: reverse vs. forward KL, matched seeds
for metric in ["rougeL_sampled", "rougeL_greedy"]:
    f = [ev(r, "dolly_test", metric) for r in runs("kd_fkl")]
    r = [ev(x, "dolly_test", metric) for x in runs("kd_rkl")]
    t = stats.ttest_rel(r, f)
    print(f"RKL - FKL, Dolly {metric}: mean diff {np.mean(np.array(r) - np.array(f)):.2f}, paired p = {t.pvalue:.4f}")

# ---------------- Fig. 2: quality vs. total GPU minutes
pts = []
for s in STUDENTS:
    extra = GEN_MIN if s == "seqkd" else (STORE_MIN if "top20s" in s else 0)
    pts.append((NAMES[s], summary[s]["min"] + extra, *summary[s]["dS"], 3))
for name, job, extra in [("SFT", L1["sft"], 0), ("SeqKD", L1["seqkd"], GEN_MIN),
                         ("FKL", L2["kd_fkl"], 0), ("RKL", L3["kd_rkl"], 0)]:
    pts.append((name, job["cost"]["train_minutes"] + extra, ev(job, "dolly_test", "rougeL_sampled"), 0, 20))

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
ACC, G, LG = "#C2185B", "#555555", "#AAAAAA"
fig, ax = plt.subplots(figsize=(7.0, 2.5))
ax.axhline(teacher["dolly_test"]["rougeL_sampled"], color=LG, lw=0.8, ls="--")
ax.text(305, 28.0, f"teacher ({teacher['dolly_test']['rougeL_sampled']:.1f})", color=G, ha="right", fontsize=7.5)
off = {("SFT", 3): (6, -3), ("SeqKD", 3): (6, -3), ("FKL", 3): (6, -3), ("RKL", 3): (6, 2),
       ("FKL-top20", 3): (6, 2), ("RKL-top20", 3): (6, -4),
       ("SFT", 20): (6, -3), ("SeqKD", 20): (0, 7), ("FKL", 20): (-6, -10), ("RKL", 20): (-6, 4)}
for name, m, s, sd, ep in pts:
    c = ACC if name.startswith("RKL") else G
    ax.errorbar(m, s, yerr=sd if sd else None, fmt="o" if ep == 3 else "s", ms=4, color=c,
                mfc=c if ep == 3 else "white", mew=1, elinewidth=0.7, capsize=1.5)
    dx, dy = off[(name, ep)]
    ax.annotate(f"{name} ({ep}ep)", (m, s), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=c,
                ha="left" if dx > 0 else ("center" if dx == 0 else "right"))
ax.set_xlim(0, 310); ax.set_ylim(16, 29.5)
ax.set_xlabel("Total T4 GPU minutes (student training + teacher generation or top-20 store)")
ax.set_ylabel("Dolly ROUGE-L, sampled")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "quality_cost.pdf"))

# ---------------- Fig. 3: development curves, 20 epochs
fig, ax = plt.subplots(figsize=(3.45, 2.2))
for name, job, c, ls in [("SFT", L1["sft"], G, "-"), ("SeqKD", L1["seqkd"], G, ":"),
                         ("FKL", L2["kd_fkl"], G, "--"), ("RKL", L3["kd_rkl"], ACC, "-")]:
    ax.plot([h["epoch"] for h in job["history"]], [h["val_rougeL_greedy"] for h in job["history"]],
            ls, color=c, lw=1.2 if name == "RKL" else 0.9, label=name)
ax.set_xlabel("Epoch"); ax.set_ylabel("Dev ROUGE-L, greedy"); ax.set_xticks([1, 3, 5, 10, 15, 20])
ax.axvline(3, color=LG, lw=0.6); ax.legend(frameon=False, fontsize=7, ncol=4, loc="lower right"); ax.set_ylim(21, 29)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "dev_curves.pdf"))

# ---------------- Fig. 4: entropy vs. sampled ROUGE-L
ent = []
def add(job, label):
    ent.append((job["eval"]["entropy_dolly_test"]["entropy_nats"], ev(job, "dolly_test", "rougeL_sampled"), label))
for k in ["kd_fkl_top20s", "kd_rkl_top20s"]: add(D[k], k)
for k in E: add(E[k], k)
for S in (S2, S3):
    for k in STUDENTS: add(S[k], k)
for k in L1: add(L1[k], k + "_20")
add(L2["kd_fkl"], "kd_fkl_20"); add(L3["kd_rkl"], "kd_rkl_20")
x = np.array([e[0] for e in ent]); y = np.array([e[1] for e in ent])
r = np.corrcoef(x, y)[0, 1]
print(f"Entropy vs. sampled ROUGE-L: Pearson r = {r:.2f} (n = {len(ent)})")
fig, ax = plt.subplots(figsize=(3.45, 2.2))
for xe, ye, lab in ent:
    c = ACC if "rkl" in lab else G
    long = lab.endswith("_20")
    ax.plot(xe, ye, "s" if long else ("^" if "pure" in lab else "o"), ms=3.5, color=c, mfc="white" if long else c, mew=0.9)
t_ent = D["teacher_entropy"]["entropy_dolly_test"]["entropy_nats"]
ax.plot(t_ent, teacher["dolly_test"]["rougeL_sampled"], "*", ms=8, color="black")
ax.annotate("teacher", (t_ent, teacher["dolly_test"]["rougeL_sampled"]), xytext=(5, -3), textcoords="offset points", fontsize=7)
ax.set_xlabel("Entropy on Dolly test answers (nats)"); ax.set_ylabel("Dolly ROUGE-L, sampled")
h = [Line2D([], [], marker="o", ls="", color=G, ms=3.5, label="3 epochs"),
     Line2D([], [], marker="s", ls="", color=G, mfc="white", ms=3.5, label="20 epochs"),
     Line2D([], [], marker="^", ls="", color=G, ms=3.5, label="no CE"),
     Line2D([], [], marker="o", ls="", color=ACC, ms=3.5, label="reverse KL")]
ax.legend(handles=h, frameon=False, fontsize=6.5, loc="lower left", ncol=2, handletextpad=0.2, columnspacing=0.8)
ax.text(2.45, 27.6, f"Pearson r = {r:.2f} (n = {len(ent)})", ha="right", fontsize=7, color=G)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "entropy.pdf"))
print("Figures written to", FIG)
