# Fig S2: does the rabies-strain classifier depend on the random seed?

The Fig S2 notebook (`figures/plot_figS2.ipynb`) sets every random seed to 42. Because 42 is a very common choice, we checked whether the reported classification accuracy (82%, main text) holds for other seeds. It does.

## What was done

`figS2_seed_robustness.py` uses the same data (`data/external_data/data_log_all.h5`), preprocessing and linear SVM as the notebook, and:

1. Reproduces the notebook with its original seeds. All three numbers match the saved notebook outputs: single 80/20 split 0.803, 4-fold CV mean 0.841, Fig S2B box-plot mean 0.810.
2. Repeats the analysis with 1000 random sets of seeds (row shuffle, train/test split, SVM, CV folds). The seeds come from a master seed drawn at run time and logged.
3. Compares the 4-fold CV accuracy with a null distribution from 1000 runs with the strain labels shuffled.
4. Tests which features carry the information: cell type alone, or starter and input counts alone.

## Results

n = 301 brains (94 CVS-N2c, 207 SAD B19). Always guessing SAD gives 0.688.

| Measure | Original seeds | 1000 random seeds: median (95% range) |
|---|---|---|
| 4-fold CV mean | 0.841 | 0.827 (0.811-0.841) |
| Single 80/20 split | 0.803 | 0.820 (0.738-0.902) |
| Fig S2B box-plot mean | 0.810 | 0.808 (0.783-0.838) |

- The 82% in the paper is the typical value. The original seeds gave a high CV mean (97.7th percentile of the random seeds).
- The single 80/20 split varies widely with the seed (0.689 to 0.951); the CV mean is the stable measure.
- Shuffled labels: CV mean 0.681 on average, maximum 0.714 over 1000 runs; p = 0.001 (the smallest value 1000 permutations can give).
- Starter and input counts alone give 0.825; cell type alone gives 0.723. The classification rests on the starter/input relationship, as stated in the paper.
- Note on Fig S2B: each box is a second 4-fold CV inside one outer test fold (about 75 brains), not the accuracy of that outer fold.
- All CVS-N2c brains in the dataset have pyramidal or interneuron starter cells (see the table in `figS2_seed_robustness_output.txt`).

## Files

- `figS2_seed_robustness.py`: the analysis.
- `figS2_seed_robustness_output.txt`: its full printed output for the run above.
- `provenance.json`: commit, command, package versions and master seed of that run (run in a Python 3.10 environment with scikit-learn 1.7.2, `dual=True` set explicitly to match older scikit-learn defaults).

The per-seed table (`figS2_seed_sweep.csv`) is not committed. To recreate it, and every number above, run from this folder:

```
python figS2_seed_robustness.py --entropy 322818408799241152331631889533192764160
```

This needs scikit-learn and PyTables (for the .h5 file) and takes about a minute.
