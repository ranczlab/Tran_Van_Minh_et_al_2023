"""Fig S2 with the brain selection described in the Methods (Tran-Van-Minh et al. 2023, Section 4.12).

The published Fig S2 used all 301 brains. The Methods state that only datasets with
pyramidal or interneuron starter cells were used. This script repeats the
classification on that selection and draws a corrected Fig S2:

A. the four test folds of one 4-fold cross-validation (strain by colour and marker,
   misclassified brains circled);
B. the accuracy of each of the four test folds (the published Fig S2B showed an
   inner cross-validation inside each test fold instead), with the accuracy of
   always predicting SAD B19 and the 95th percentile of the shuffled-label null.

The reported accuracy is the median over 20 cross-validation seeds; the figure shows
the seed whose mean accuracy is closest to that median. Starter and input numbers
are scaled inside each training fold (for plotting only, on all selected brains). Seeds come from a master seed drawn at run time
and logged; pass it back with --entropy to reproduce a run.

Usage (from this folder):
    python figS2_methods_selection.py                 # new random master seed
    python figS2_methods_selection.py --entropy <int> # reproduce a logged run
"""
import argparse, json, os, subprocess, sys, warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("error", category=FitFailedWarning)
warnings.simplefilter("always", ConvergenceWarning)
n_conv = 0
_show = warnings.showwarning
def _showwarning(message, category, *a, **k):
    global n_conv
    if issubclass(category, ConvergenceWarning):
        n_conv += 1
    else:
        _show(message, category, *a, **k)
warnings.showwarning = _showwarning

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--repo", default=str(HERE.parent), help="repo root (default: parent folder)")
p.add_argument("--entropy", type=int, default=None, help="master seed entropy to reproduce a run")
p.add_argument("--n-perm", type=int, default=1000, help="label permutations for the null")
p.add_argument("--n-cv-seeds", type=int, default=20, help="CV seeds per test statistic")
p.add_argument("--out", default=str(HERE))
p.add_argument("--git-commit", default=None, help="commit to record when git is not available (run on a copy of the repo)")
args = p.parse_args()
for name in ("n_perm", "n_cv_seeds"):
    if getattr(args, name) < 1:
        p.error(f"--{name.replace('_', '-')} must be at least 1")


def git(*a):
    try:
        return subprocess.run(["git", "-C", args.repo, *a], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None
git_commit, git_status = git("rev-parse", "HEAD"), git("status", "--porcelain")  # before any output is written
if git_commit is None:
    git_commit, git_status = args.git_commit, "unknown (run on a copy of the repo)"

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
raw = pd.read_hdf(os.path.join(args.repo, "data/external_data/data_log_all.h5"))

# selection described in the Methods: pyramidal or interneuron starter cells
d = raw.dropna()
d = d[d.cell_type.isin(["Pyr", "interneuron"])].reset_index(drop=True)
plot_xy = MinMaxScaler((0, 1)).fit_transform(d[["starter", "input"]])   # plotting coordinates only
cats = pd.Categorical(d.rabies)
y = pd.Series(cats.codes)
names = list(cats.categories)                      # ["N2C", "SAD"]
X = pd.get_dummies(d[["cell_type", "starter", "input"]])


def model(Xm, seed=0):
    """LinearSVC (dual=True, the scikit-learn < 1.3 default used when the paper was made),
    with starter and input numbers scaled to 0-1 inside each training fold."""
    num = [c for c in ("starter", "input") if c in Xm.columns]
    svc = LinearSVC(dual=True, random_state=seed)
    if not num:
        return svc
    return make_pipeline(ColumnTransformer([("mm", MinMaxScaler((0, 1)), num)], remainder="passthrough"), svc)


lines = []
def log(s=""):
    print(s); lines.append(s)

counts = np.bincount(y)
baseline = counts.max() / len(y)
log(f"Selection as in the Methods (pyramidal or interneuron starter cells): n = {len(y)} brains; "
    f"{names[0]} {counts[0]}, {names[1]} {counts[1]}; always-{names[int(np.argmax(counts))]} baseline {baseline:.4f}")

ss = np.random.SeedSequence(args.entropy)
rng = np.random.default_rng(ss)
log(f"master seed entropy: {ss.entropy}")
cv_seeds = [int(c) for c in rng.integers(1, 2**31 - 1, size=args.n_cv_seeds)]


def cv_scores(Xm, ym, seed):
    return cross_val_score(model(Xm), Xm, ym, cv=StratifiedKFold(4, shuffle=True, random_state=seed))


def stat(Xm, ym):
    return float(np.median([cv_scores(Xm, ym, c).mean() for c in cv_seeds]))


means = np.array([cv_scores(X, y, c).mean() for c in cv_seeds])
obs = float(np.median(means))
null = np.array([stat(X, pd.Series(rng.permutation(y.values))) for _ in range(args.n_perm)])
null95 = float(np.quantile(null, 0.95))
pval = (np.sum(null >= obs) + 1) / (len(null) + 1)
log(f"\n4-fold CV accuracy, median over {args.n_cv_seeds} CV seeds: {obs:.3f} (range {means.min():.3f}-{means.max():.3f})")
log(f"Labels shuffled across brains ({args.n_perm} permutations, same statistic): mean {null.mean():.3f}, "
    f"95th percentile {null95:.3f}, max {null.max():.3f}; p = {pval:.4f}")
log(f"Feature subsets: cell type only {stat(X[[c for c in X.columns if c.startswith('cell_type')]], y):.3f}; "
    f"starter + input only {stat(X[['starter', 'input']], y):.3f}")
log("\nRabies strain by source dataset:\n" + pd.crosstab(d.dataset, d.rabies, margins=True).to_string())

# the CV seed shown in the figure: mean accuracy closest to the median
fig_seed = cv_seeds[int(np.argmin(np.abs(means - obs)))]
folds = list(StratifiedKFold(4, shuffle=True, random_state=fig_seed).split(X, y))
fold_acc, fold_pred = [], []
for tr, te in folds:
    clf = model(X).fit(X.iloc[tr], y.iloc[tr])
    pred = clf.predict(X.iloc[te])
    fold_pred.append(pred)
    fold_acc.append(float((pred == y.iloc[te].values).mean()))
log(f"\nFigure: CV seed {fig_seed}; test-fold accuracies " + ", ".join(f"{a:.3f}" for a in fold_acc)
    + f" (mean {np.mean(fold_acc):.3f})")
# null for single test folds: the figure's folds with shuffled labels
fold_null = []
for _ in range(args.n_perm):
    yp = pd.Series(rng.permutation(y.values))
    for tr, te in folds:
        fold_null.append(model(X).fit(X.iloc[tr], yp.iloc[tr]).score(X.iloc[te], yp.iloc[te]))
fold_null95 = float(np.quantile(fold_null, 0.95))
log(f"Single test folds with shuffled labels ({args.n_perm} permutations x 4 folds): mean {np.mean(fold_null):.3f}, "
    f"95th percentile {fold_null95:.3f}; folds above it: {sum(a > fold_null95 for a in fold_acc)} of 4")
log(f"Convergence warnings raised by LinearSVC during the run: {n_conv}")

# ---- corrected Fig S2 ----
# Methods:
# 1. Brains with pyramidal or interneuron starter cells only, as stated in the Methods; log starter and log input numbers scaled to 0-1 inside each training fold (plotted on a 0-1 scale of all these brains).
# 2. Linear support vector classifier of rabies strain from cell type, starter and input numbers, 4-fold stratified cross-validation.
# 3. A: the four test folds of the cross-validation seed whose mean accuracy is closest to the median over 20 seeds; misclassified brains circled.
# 4. B: accuracy of each test fold; dashed line, accuracy of always predicting SAD B19; dotted line, 95th percentile of single test-fold accuracies with shuffled labels (1000 permutations, same folds).
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "normal",
    "xtick.direction": "out", "ytick.direction": "out",
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
})
COL = {"N2C": "#1F5FA8", "SAD": "#D98616"}
MRK = {"N2C": "o", "SAD": "^"}
LAB = {"N2C": "CVS-N2c", "SAD": "SAD B19"}

fig = plt.figure(figsize=(7.2, 4.2))
outer = fig.add_gridspec(1, 2, width_ratios=[2.1, 1], wspace=0.32)
inner = outer[0].subgridspec(2, 2, wspace=0.08, hspace=0.28)
axA = [fig.add_subplot(inner[i // 2, i % 2]) for i in range(4)]
axB = fig.add_subplot(outer[1])
xs, ys = plot_xy[:, 0], plot_xy[:, 1]
for k, (ax, (tr, te), pred) in enumerate(zip(axA, folds, fold_pred)):
    yt = y.values[te]
    for c, s in enumerate(names):
        m = yt == c
        ax.scatter(xs[te][m], ys[te][m], marker=MRK[s], s=14, color=COL[s], linewidths=0, zorder=2)
    wrong = pred != yt
    ax.scatter(xs[te][wrong], ys[te][wrong], s=60, facecolors="none", edgecolors="black", linewidths=0.8, zorder=3)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_title(f"Test fold {k + 1}: {fold_acc[k]:.2f} correct", fontsize=8)
    if k % 2:
        ax.tick_params(labelleft=False)
    else:
        ax.set_ylabel("Input cells\n(scaled log)")
    if k < 2:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("Starter cells (scaled log)")
axA[0].text(-0.42, 1.12, "A", transform=axA[0].transAxes, fontsize=10, fontweight="bold")
handles = [Line2D([], [], ls="", marker=MRK[s], color=COL[s], markersize=5, label=LAB[s]) for s in names]
handles.append(Line2D([], [], ls="", marker="o", markerfacecolor="none", markeredgecolor="black", markersize=7, label="Misclassified"))
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.36, 0.985), ncol=3, handletextpad=0.3, columnspacing=1.2)

axB.scatter(range(1, 5), fold_acc, s=22, color="black", zorder=3)
axB.hlines(np.mean(fold_acc), 0.6, 4.4, color="black", lw=1.2)
axB.axhline(baseline, color="#6B6B6B", ls="--", lw=0.9)
axB.axhline(fold_null95, color="#6B6B6B", ls=":", lw=1.1)
axB.text(4.45, baseline - 0.004, f"Always {LAB[names[int(np.argmax(counts))]]}", fontsize=7, color="#6B6B6B", va="top", ha="left")
axB.text(4.45, fold_null95 + 0.004, "Shuffled labels,\n95th percentile", fontsize=7, color="#6B6B6B", va="bottom", ha="left")
axB.text(4.45, np.mean(fold_acc), "Mean", fontsize=7, va="center", ha="left")
axB.set_xlim(0.5, 4.5); axB.set_xticks(range(1, 5))
axB.set_ylim(0.5, 1.0)
axB.set_xlabel("Test fold"); axB.set_ylabel("Accuracy")
axB.set_title("Test-fold accuracy", fontsize=9)
axB.text(-0.32, 1.06, "B", transform=axB.transAxes, fontsize=10, fontweight="bold")
fig.savefig(out / "figS2_methods_selection.png")

(out / "figS2_methods_selection_output.txt").write_text("\n".join(lines) + "\n")
prov = {
    "script": Path(__file__).name,
    "command": " ".join([Path(sys.executable).name] + sys.argv),
    "run_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "git_commit": git_commit,
    "git_uncommitted": git_status,
    "master_seed_entropy": str(ss.entropy),
    "figure_cv_seed": fig_seed,
    "python": sys.version.split()[0],
    "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
    "matplotlib": matplotlib.__version__,
}
(out / "provenance_methods_selection.json").write_text(json.dumps(prov, indent=2) + "\n")
