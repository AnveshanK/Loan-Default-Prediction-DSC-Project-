"""End-term step 4: Plots 1-5, the sensitivity histogram, the speed-up table and the
conclusion numbers, all from outputs/endterm/{models.json, runs.csv, coreset.json}.

Every point is the median of the 5 repetitions; error bars run from the min to the max.
"""
import json

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUT, SIZES, save_json

runs = pd.read_csv(OUT / "runs.csv")
models = json.loads((OUT / "models.json").read_text())
cs = json.loads((OUT / "coreset.json").read_text())
full = models["models"][0]
T_full = models["T_full_seconds"]
runs["T_total"] = runs["T_build"] + runs["T_train"]

STYLE = {  # colour (categorical slots 1-3, uniform = neutral baseline), marker, label
    "coreset":  ("#257de0", "o", "Coreset (sensitivity sampling)"),
    "leverage": ("#f47230", "s", "Leverage-score sampling"),
    "row_norm": ("#00b894", "^", "Row-norm sampling"),
    "uniform":  ("#7a7a7a", "D", "Uniform sampling (baseline)"),
}
DODGE = {"coreset": 0.94, "leverage": 0.98, "row_norm": 1.02, "uniform": 1.06}
INK, GRID = "#191919", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK, "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "savefig.bbox": "tight",
})

stats = runs.groupby(["method", "m"]).agg(["median", "min", "max"])


def series(ax, method, col, dodge=True, **kw):
    c, mk, lab = STYLE[method]
    s = stats.loc[method][col]
    x = np.array(s.index) * (DODGE[method] if dodge else 1)
    ls = "--" if method == "uniform" else "-"
    ax.errorbar(x, s["median"], yerr=[s["median"] - s["min"], s["max"] - s["median"]],
                color=c, marker=mk, ms=6, ls=ls, capsize=2.5, elinewidth=1, label=lab,
                markeredgecolor="white", markeredgewidth=0.8, **kw)


def finish(fig, ax, name, xlabel="Rows kept, m (log scale)"):
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [f"{m // 1000}k" if m >= 1000 else str(m) for m in SIZES])
    ax.minorticks_off() if ax.get_yscale() == "linear" else None
    ax.set_xlabel(xlabel)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


# --- Plot 1: test F1 and test accuracy vs m ----------------------------------------------
for col, lab, key, name in [("test_f1", "Test F1 (default = positive class)", "f1", "plot1_f1"),
                            ("test_accuracy", "Test accuracy", "accuracy", "plot1_accuracy")]:
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for mth in STYLE:
        series(ax, mth, col)
    ax.axhline(full["test"][key], color=INK, lw=1.5, label=f"Full model ({full['test'][key]:.3f})")
    ax.set_ylabel(lab)
    ax.legend(loc="lower right", fontsize=8.5)
    finish(fig, ax, name)

# --- Plot 2: time vs m --------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4))
for mth in STYLE:
    series(ax, mth, "T_total", dodge=False)
for mth in ["coreset", "leverage", "row_norm"]:
    s = stats.loc[mth]["T_train"]["median"]
    ax.plot(s.index, s.values, color=STYLE[mth][0], ls=":", lw=1.5)
ax.plot([], [], color="#666666", ls=":", lw=1.5, label="Training on the sample only, T_train (dotted)")
ax.axhline(T_full, color=INK, lw=1.5, label=f"Full model, T_full = {T_full:.1f} s")
ax.set_yscale("log")
ax.set_ylabel("Seconds (log scale): build + train, solid")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, ncol=2)
finish(fig, ax, "plot2_time")

# speed-up table
rows = []
for m in [5_000, 20_000, 50_000]:
    r = {"m": m}
    for mth in STYLE:
        t = stats.loc[(mth, m)]["T_total"]["median"]
        r[f"{mth}_seconds"] = round(t, 3)
        r[f"{mth}_speedup"] = round(T_full / t, 2)
    rows.append(r)
speed = pd.DataFrame(rows)
speed.to_csv(OUT / "speedup.csv", index=False)

# --- sensitivity histogram (repetition 0) -------------------------------------------------
edges = np.array(cs["hist_edges"])
counts = np.array(cs["reps"][0]["s_over_S_hist"])
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color="#257de0",
       edgecolor="white", linewidth=0.6)
ax.axvline(1 / cs["n"], color=INK, lw=1.2, ls="--")
ax.text(1 / cs["n"] * 1.15, counts.max() * 0.92, "uniform, 1/n", fontsize=8.5, color=INK)
ax.set_xscale("log")
nz = np.flatnonzero(counts)
ax.set_xlim(edges[nz[0]], edges[nz[-1] + 1])
ax.set_xlabel("Sampling probability s_i / S (log scale)")
ax.set_ylabel("Loans in P")
fig.savefig(OUT / "sens_hist.pdf")
fig.savefig(OUT / "sens_hist.png", dpi=200)
plt.close(fig)

# --- Plots 3-5: coreset vs uniform, log-log -----------------------------------------------
def slope(method, col, m_min=2_000):
    s = stats.loc[method][col]["median"]
    s = s[s.index >= m_min]
    return float(np.polyfit(np.log(s.index), np.log(s.values), 1)[0])


slopes = {}
for col, ylab, name in [
        ("train_gap", "Training gap  F(P, y*)/opt − 1", "plot3_train_gap"),
        ("test_gap", "Test gap  |F(P_test, y*)/F(P, x*) − 1|  (mean loss)", "plot4_test_gap"),
        ("param_diff", "Model difference  ‖y* − x*‖ / ‖x*‖", "plot5_param_diff")]:
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for mth in ["coreset", "uniform"]:
        series(ax, mth, col)
        slopes[f"{col}_{mth}"] = slope(mth, col)
    if col == "test_gap":
        ax.axhline(cs["test_gap_full_model"], color=INK, lw=1.5,
                   label=f"Full model x* ({cs['test_gap_full_model']:.4f})")
    ax.set_yscale("log")
    if col == "param_diff":
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if v in (0.2, 0.3, 0.5, 2, 3, 5) else ""))
    ax.set_ylabel(ylab)
    ax.legend(loc="upper right", fontsize=8.5)
    finish(fig, ax, name)

# --- conclusion numbers ---------------------------------------------------------------------
f1_full, acc_full = full["test"]["f1"], full["test"]["accuracy"]
med = stats.xs("median", axis=1, level=1)
choice = {}
for mth in STYLE:
    ok = [m for m in SIZES if med.loc[(mth, m), "test_f1"] >= 0.99 * f1_full]
    choice[mth] = ok[0] if ok else None
m_use = choice["coreset"]
at = {mth: {"test_f1": med.loc[(mth, m_use), "test_f1"], "test_accuracy": med.loc[(mth, m_use), "test_accuracy"],
            "train_gap": med.loc[(mth, m_use), "train_gap"], "test_gap": med.loc[(mth, m_use), "test_gap"],
            "param_diff": med.loc[(mth, m_use), "param_diff"],
            "seconds": med.loc[(mth, m_use), "T_total"], "speedup": T_full / med.loc[(mth, m_use), "T_total"]}
      for mth in STYLE}
gap_ratio = {f"m={m}": med.loc[("uniform", m), "train_gap"] / med.loc[("coreset", m), "train_gap"] for m in SIZES}
summary = {
    "full_model": {"test_f1": f1_full, "test_accuracy": acc_full, "T_full_seconds": T_full},
    "smallest_m_within_1pct_of_full_f1": choice,
    "chosen_m": m_use, "at_chosen_m": at,
    "uniform_over_coreset_train_gap": gap_ratio,
    "loglog_slopes_m_ge_2000": slopes,
    "alpha_max_over_reps": max(r["alpha_max"] for r in cs["reps"]),
    "S_median": float(np.median([r["S"] for r in cs["reps"]])),
    "speedup_table": rows,
}
save_json(summary, OUT / "summary.json")
print(json.dumps(summary, indent=2, default=float))
