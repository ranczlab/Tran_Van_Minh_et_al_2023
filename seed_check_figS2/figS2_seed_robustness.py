"""Seed robustness of the Fig S2 rabies-strain classifier (Tran-Van-Minh et al. 2023).

The original notebook (figures/plot_figS2.ipynb) fixes every random seed to 42
(and the row shuffle to 0). This script:

1. reproduces that run exactly (the notebook's own seeds and unseeded fits);
2. repeats the analysis over many random seeds (legacy protocol: the scaler is
   fitted on all brains before splitting, as in the notebook);
3. compares the classifier with a label-permutation null, using the same
   statistic for observed and shuffled labels (median over several CV seeds
   of the 4-fold CV accuracy);
4. checks which features carry the information, and the effect of fitting the
   scaler inside each training fold;
5. tabulates rabies strain by source dataset. Every dataset used one strain
   only, so strain and dataset (lab) cannot be separated with these data.

Seed 42 is used ONLY in step 1, to match the published notebook. All other
seeds come from a master seed drawn at run time and written to the output;
pass it back with --entropy to reproduce a run exactly.

Usage (from this folder):
    python figS2_seed_robustness.py                 # new random master seed
    python figS2_seed_robustness.py --entropy <int> # reproduce a logged run
"""
import argparse, json, os, subprocess, sys, warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

# a failed fit stops the run; convergence warnings are counted and reported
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
p.add_argument("--n-seeds", type=int, default=1000, help="random seed sets for the sweep")
p.add_argument("--n-perm", type=int, default=1000, help="label permutations for the null")
p.add_argument("--n-cv-seeds", type=int, default=20, help="CV seeds per test statistic")
p.add_argument("--out", default=str(HERE))
args = p.parse_args()
for name in ("n_seeds", "n_perm", "n_cv_seeds"):
    if getattr(args, name) < 1:
        p.error(f"--{name.replace('_', '-')} must be at least 1")


def git(*a):
    try:
        return subprocess.run(["git", "-C", args.repo, *a], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None
git_commit, git_status = git("rev-parse", "HEAD"), git("status", "--porcelain")  # before any output is written

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
raw = pd.read_hdf(os.path.join(args.repo, "data/external_data/data_log_all.h5"))


def prep(shuffle_seed, scale=True):
    """Same preprocessing as plot_figS2.ipynb, cells 4-9 (scale=False leaves log counts unscaled)."""
    d = raw.copy()
    if scale:
        d[["starter", "input"]] = MinMaxScaler((0, 1)).fit_transform(d[["starter", "input"]])
    d = d.sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)
    d = d.reset_index(drop=True).dropna()
    y = pd.Series(pd.Categorical(d.rabies).codes, index=d.index)
    X = pd.get_dummies(d[["cell_type", "starter", "input"]])
    return X, y


def svc(seed=None):
    # dual=True is the scikit-learn < 1.3 default used when the paper was made
    return LinearSVC(dual=True, random_state=seed)


def run(shuffle_seed, split_seed, svc_seed, cv_seed, legacy=False):
    """The three accuracies the notebook computes: single 80/20 split (cell 16),
    4-fold CV mean (cell 19) and the mean of the Fig S2B box plot (inner 4-fold
    CV inside each outer test fold, cell 18). legacy=True leaves the CV fits
    unseeded, as in the notebook."""
    fold_seed = None if legacy else svc_seed
    X, y = prep(shuffle_seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=split_seed)
    single = svc(svc_seed).fit(Xtr, ytr).score(Xte, yte)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=cv_seed)
    folds, inner = [], []
    for tr, te in cv.split(X, y):
        clf = svc(fold_seed).fit(X.iloc[tr], y.iloc[tr])
        folds.append(clf.score(X.iloc[te], y.iloc[te]))
        inner.append(cross_val_score(svc(fold_seed), X.iloc[te], y.iloc[te], scoring="accuracy", cv=cv).mean())
    return single, np.mean(folds), np.mean(inner)


lines = []
def log(s=""):
    print(s); lines.append(s)

# 1. reproduce the published notebook
s, f, i = run(0, 42, 42, 42, legacy=True)
log(f"Reproduction of plot_figS2.ipynb (shuffle 0, other seeds 42): single split {s:.4f}, "
    f"4-fold CV mean {f:.4f}, Fig S2B box-plot mean {i:.4f}")
X, y = prep(0)
counts = np.bincount(y)
log(f"n = {len(y)} brains; N2C {counts[0]}, SAD {counts[1]}; always-SAD baseline {counts.max()/len(y):.4f}")
log("Cell-type features used: " + ", ".join(c.replace("cell_type_", "") for c in X.columns if c.startswith("cell_type_")))

# 2. seed sweep (legacy protocol)
ss = np.random.SeedSequence(args.entropy)
rng = np.random.default_rng(ss)
log(f"master seed entropy: {ss.entropy}")
seeds = rng.integers(1, 2**31 - 1, size=(args.n_seeds, 4))
res = pd.DataFrame([run(*map(int, r)) for r in seeds], columns=["single_split", "cv4_mean", "figS2B_mean"])
res[["shuffle_seed", "split_seed", "svc_seed", "cv_seed"]] = seeds
log(f"\nOver {args.n_seeds} random seed sets (scaler fitted on all brains, as in the notebook):")
for c in ["single_split", "cv4_mean", "figS2B_mean"]:
    v = res[c]; q = v.quantile([0.025, 0.5, 0.975]).values
    log(f"  {c:13s} median {q[1]:.3f}, 95% range {q[0]:.3f}-{q[2]:.3f}, min {v.min():.3f}, max {v.max():.3f}")
log(f"  seed-42 4-fold CV mean ({f:.4f}) is at percentile {(res.cv4_mean < f).mean()*100:.1f}")

# 3. permutation null, same statistic for observed and shuffled labels
cv_seeds = [int(c) for c in rng.integers(1, 2**31 - 1, size=args.n_cv_seeds)]
def stat(Xm, ym, model=None):
    m = model if model is not None else svc(0)
    return float(np.median([cross_val_score(m, Xm, ym, cv=StratifiedKFold(4, shuffle=True, random_state=c)).mean()
                            for c in cv_seeds]))
obs = stat(X, y)
null = np.array([stat(X, pd.Series(rng.permutation(y.values), index=y.index)) for _ in range(args.n_perm)])
pval = (np.sum(null >= obs) + 1) / (len(null) + 1)
log(f"\nTest statistic: median over {args.n_cv_seeds} CV seeds of the 4-fold CV accuracy")
log(f"  observed {obs:.3f}; labels shuffled across all brains ({args.n_perm} permutations): "
    f"mean {null.mean():.3f}, 95th percentile {np.quantile(null, 0.95):.3f}, max {null.max():.3f}; p = {pval:.4f}")

# 4. features and scaler
log(f"\nSame statistic, feature subsets: cell type only {stat(X[[c for c in X.columns if c.startswith('cell_type')]], y):.3f}; "
    f"starter + input only {stat(X[['starter', 'input']], y):.3f}")
Xu, yu = prep(0, scale=False)
pipe = make_pipeline(ColumnTransformer([("mm", MinMaxScaler(), ["starter", "input"])], remainder="passthrough"), svc(0))
log(f"Scaler fitted inside each training fold: {stat(Xu, yu, pipe):.3f} (scaler on all brains: {obs:.3f})")

# 5. strain by dataset
d = raw.dropna()
tab = pd.crosstab(d.dataset, d.rabies)
n_mixed = int(((tab > 0).sum(axis=1) > 1).sum())
log(f"\nRabies strain by source dataset ({n_mixed} of {len(tab)} datasets contain both strains):\n"
    + pd.crosstab(d.dataset, d.rabies, margins=True).to_string())
if n_mixed == 0:
    log("No dataset contains both strains: strain and dataset (lab) cannot be separated, "
        "and a within-dataset permutation test is not possible.")
log("\nBrains by cell type and rabies strain:\n" + pd.crosstab(d.cell_type, d.rabies).to_string())
log(f"\nConvergence warnings raised by LinearSVC during the run: {n_conv}")

res.to_csv(out / "figS2_seed_sweep.csv", index=False)
(out / "figS2_seed_robustness_output.txt").write_text("\n".join(lines) + "\n")
prov = {
    "script": Path(__file__).name,
    "command": " ".join([Path(sys.executable).name] + sys.argv),
    "run_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "git_commit": git_commit,
    "git_uncommitted": git_status,
    "master_seed_entropy": str(ss.entropy),
    "python": sys.version.split()[0],
    "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
}
(out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
