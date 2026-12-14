"""Seed robustness of the Fig S2 rabies-strain classifier (Tran-Van-Minh et al. 2023).

The original notebook (figures/plot_figS2.ipynb) fixes every random seed to 42
(and the row shuffle to 0). This script first reproduces that run exactly, then
repeats the analysis over many random seeds and compares it with a
label-permutation null.

Seed 42 is used ONLY in the reproduction step, to match the published notebook.
All other seeds come from a master seed drawn at run time and written to the
output; pass it back with --entropy to reproduce a run exactly.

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
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--repo", default=str(HERE.parent), help="repo root (default: parent folder)")
p.add_argument("--entropy", type=int, default=None, help="master seed entropy to reproduce a run")
p.add_argument("--n-seeds", type=int, default=1000)
p.add_argument("--n-perm", type=int, default=1000)
p.add_argument("--out", default=str(HERE))
args = p.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

raw = pd.read_hdf(os.path.join(args.repo, "data/external_data/data_log_all.h5"))


def prep(shuffle_seed):
    """Same preprocessing as plot_figS2.ipynb, cells 4-9."""
    d = raw.copy()
    d[["starter", "input"]] = MinMaxScaler((0, 1)).fit_transform(d[["starter", "input"]])
    d = d.sample(frac=1, random_state=shuffle_seed).reset_index(drop=True)
    d = d.reset_index(drop=True).dropna()
    y = pd.Series(pd.Categorical(d.rabies).codes, index=d.index)
    X = pd.get_dummies(d[["cell_type", "starter", "input"]])
    return X, y


def svc(seed=None):
    # dual=True is the scikit-learn < 1.3 default used when the paper was made
    return LinearSVC(dual=True, random_state=seed)


def run(shuffle_seed, split_seed, svc_seed, cv_seed):
    """Returns the three accuracies the notebook computes:
    single 80/20 split (cell 16), 4-fold CV mean (cell 19),
    and the mean of the Fig S2B box plot (inner 4-fold CV inside each test fold, cell 18)."""
    X, y = prep(shuffle_seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=split_seed)
    single = svc(svc_seed).fit(Xtr, ytr).score(Xte, yte)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=cv_seed)
    folds, inner = [], []
    for tr, te in cv.split(X, y):
        clf = svc().fit(X.iloc[tr], y.iloc[tr])
        folds.append(clf.score(X.iloc[te], y.iloc[te]))
        inner.append(cross_val_score(svc(), X.iloc[te], y.iloc[te], scoring="accuracy", cv=cv).mean())
    return single, np.mean(folds), np.mean(inner)


def cv4(X, y, seed):
    return cross_val_score(svc(), X, y, cv=StratifiedKFold(4, shuffle=True, random_state=seed)).mean()


lines = []
def log(s=""):
    print(s); lines.append(s)

# 1. reproduce the published notebook
s, f, i = run(0, 42, 42, 42)
log(f"Reproduction of plot_figS2.ipynb (shuffle 0, other seeds 42): single split {s:.4f}, "
    f"4-fold CV mean {f:.4f}, Fig S2B box-plot mean {i:.4f}")
X, y = prep(0)
counts = np.bincount(y)
log(f"n = {len(y)} brains; N2C {counts[0]}, SAD {counts[1]}; always-SAD baseline {counts.max()/len(y):.4f}")

# 2. seed sweep
ss = np.random.SeedSequence(args.entropy)
rng = np.random.default_rng(ss)
log(f"master seed entropy: {ss.entropy}")
seeds = rng.integers(1, 2**31 - 1, size=(args.n_seeds, 4))
res = pd.DataFrame([run(*map(int, r)) for r in seeds], columns=["single_split", "cv4_mean", "figS2B_mean"])
res[["shuffle_seed", "split_seed", "svc_seed", "cv_seed"]] = seeds
res.to_csv(out / "figS2_seed_sweep.csv", index=False)
log(f"\nOver {args.n_seeds} random seeds:")
for c in ["single_split", "cv4_mean", "figS2B_mean"]:
    v = res[c]; q = v.quantile([0.025, 0.5, 0.975]).values
    log(f"  {c:13s} median {q[1]:.3f}, 95% range {q[0]:.3f}-{q[2]:.3f}, min {v.min():.3f}, max {v.max():.3f}")
log(f"  seed-42 4-fold CV mean ({f:.4f}) is at percentile {(res.cv4_mean < f).mean()*100:.1f}")

# 3. permutation null (strain labels shuffled)
null = np.array([cv4(X, pd.Series(rng.permutation(y.values), index=y.index), int(rng.integers(1, 2**31 - 1)))
                 for _ in range(args.n_perm)])
obs = res.cv4_mean.median()
pval = (np.sum(null >= obs) + 1) / (len(null) + 1)
log(f"\nShuffled-label null, 4-fold CV mean over {args.n_perm} permutations: mean {null.mean():.3f}, "
    f"95th percentile {np.quantile(null, 0.95):.3f}, max {null.max():.3f}; p = {pval:.4f}")

# 4. which features carry the information
cv_seeds = seeds[:200, 3]
ct = np.array([cv4(X[[c for c in X.columns if c.startswith("cell_type")]], y, int(s)) for s in cv_seeds])
si = np.array([cv4(X[["starter", "input"]], y, int(s)) for s in cv_seeds])
log(f"\nFeature control (4-fold CV mean, 200 seeds): cell type only {ct.mean():.3f} ({ct.min():.3f}-{ct.max():.3f}); "
    f"starter + input only {si.mean():.3f} ({si.min():.3f}-{si.max():.3f})")
d = raw.dropna()
log("\nBrains by cell type and rabies strain:\n" + pd.crosstab(d.cell_type, d.rabies).to_string())

(out / "figS2_seed_robustness_output.txt").write_text("\n".join(lines) + "\n")

# provenance side file
def git(*a):
    try:
        return subprocess.run(["git", "-C", args.repo, *a], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None
prov = {
    "script": Path(__file__).name,
    "command": " ".join([Path(sys.executable).name] + sys.argv),
    "run_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "git_commit": git("rev-parse", "HEAD"),
    "git_uncommitted": git("status", "--porcelain"),
    "master_seed_entropy": str(ss.entropy),
    "python": sys.version.split()[0],
    "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
}
(out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
