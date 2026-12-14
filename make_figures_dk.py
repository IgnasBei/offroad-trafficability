r"""Make the Denmark report figures from evaluate.py's results (satellite-only inputs).

Usage: python make_figures_dk.py <project folder> <output folder, e.g. figures>
Reads <project>/outputs/eval_dk_spacetime.json and eval_dk_year.json.
Writes fig_auc_inputs.pdf (test AUC by input set, both splits) and fig_roc_dk.pdf (ROC curves).
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

project, out_dir = sys.argv[1], sys.argv[2]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3, fixed order
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def load(name):
    with open(f"{project}/outputs/{name}", encoding="utf-8") as f:
        return json.load(f)["results"]


splits = {"New places and dates (5 splits)": (load("eval_dk_spacetime.json"), BLUE, -0.15),
          "Train before 2025, test 2025–26 (3 seeds)": (load("eval_dk_year.json"), ORANGE, 0.15)}

# --- Test AUC by input set ----------------------------------------------------------------------
setups = {
    "All inputs (optical, radar, terrain)": "All inputs",
    "Radar + terrain (optical hidden)": "Radar + terrain",
    "Optical + terrain, no radar": "Optical + terrain",
    "Optical + radar, no terrain": "Optical + radar",
    "Month-only guess": "Month-only guess",
}
y = np.arange(len(setups))[::-1]
fig, ax = plt.subplots(figsize=(6.2, 3.1))
for label, (results, color, offset) in splits.items():
    for row, name in zip(y, setups):
        values = [run["auc"] for run in results[name]]
        ax.scatter(values, [row + offset] * len(values), s=14, color=color, alpha=0.45, linewidths=0, zorder=2)
        ax.scatter([np.mean(values)], [row + offset], s=70, marker="|", color=color, linewidths=2.2, zorder=3,
                   label=label if row == y[0] else None)
ax.set_yticks(y, list(setups.values()))
ax.set_xlabel("Test AUC (dots: single runs, bar: mean)")
ax.set_xlim(0.63, 0.84)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=7.5, frameon=False, handletextpad=0.3)
fig.tight_layout()
fig.savefig(f"{out_dir}/fig_auc_inputs.pdf")


# --- ROC curves, pooled over the space-time splits ----------------------------------------------
def roc(truth, prob_safe):
    """Unsafe found vs safe flagged as the threshold on P(safe) rises."""
    truth, score = np.asarray(truth), -np.asarray(prob_safe)
    order = np.argsort(-score, kind="mergesort")
    unsafe = (truth[order] == 0).astype(float)
    tpr = np.concatenate([[0], np.cumsum(unsafe) / unsafe.sum()])
    fpr = np.concatenate([[0], np.cumsum(1 - unsafe) / (1 - unsafe).sum()])
    return fpr, tpr


results = splits["New places and dates (5 splits)"][0]
curves = (("All inputs (optical, radar, terrain)", "All inputs", BLUE),
          ("Optical + radar, no terrain", "Optical + radar, no terrain", ORANGE),
          ("Month-only guess", "Month-only guess", AQUA))
fig, ax = plt.subplots(figsize=(3.6, 3.1))
ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
for name, label, color in curves:
    truth = np.concatenate([run["predictions"]["truth"] for run in results[name]])
    prob = np.concatenate([run["predictions"]["prob_safe"] for run in results[name]])
    fpr, tpr = roc(truth, prob)
    auc = np.mean([run["auc"] for run in results[name]])
    ax.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC {auc:.2f})")
ax.axhline(0.9, color=MUTED, lw=0.8, ls="--")
ax.text(0.02, 0.915, "90% of unsafe found", ha="left", va="bottom", fontsize=7, color=MUTED)
ax.set_xlabel("Safe patches flagged unsafe")
ax.set_ylabel("Unsafe patches found")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(f"{out_dir}/fig_roc_dk.pdf")
print("Wrote fig_auc_inputs.pdf and fig_roc_dk.pdf")
