# Fig S2: does the rabies-strain classifier depend on the random seed?

The Fig S2 notebook (`figures/plot_figS2.ipynb`) sets every random seed to 42. Because 42 is a very common choice, we checked whether the reported classification accuracy (82%, main text) holds for other seeds. It does. The check also showed that strain and source dataset cannot be separated in these data (see Limitations).

## What was done

`figS2_seed_robustness.py` uses the same data (`data/external_data/data_log_all.h5`), preprocessing and linear SVM as the notebook, and:

1. Reproduces the notebook with its original seeds. All three numbers match the saved notebook outputs: single 80/20 split 0.803, 4-fold CV mean 0.841, Fig S2B box-plot mean 0.810.
2. Repeats the analysis with 1000 random sets of seeds (row shuffle, train/test split, SVM, CV folds), with the scaler fitted on all brains as in the notebook. The seeds come from a master seed drawn at run time and logged.
3. Tests the classifier against shuffled strain labels. The same statistic is used for observed and shuffled labels: the median, over 20 CV seeds, of the 4-fold CV accuracy.
4. Tests which features carry the information (cell type alone, or starter and input counts alone), and refits with the scaler fitted inside each training fold.
5. Tabulates strain by source dataset and by cell type.

## Results

n = 301 brains (94 CVS-N2c, 207 SAD B19). Always guessing SAD gives 0.688.

| Measure | Original seeds | 1000 random seeds: median (95% range) |
|---|---|---|
| 4-fold CV mean | 0.841 | 0.827 (0.811-0.841) |
| Single 80/20 split | 0.803 | 0.820 (0.738-0.918) |
| Fig S2B box-plot mean | 0.810 | 0.810 (0.781-0.838) |

- The 82% in the paper is the typical value. The original seeds gave a high CV mean (98th percentile of the random seeds).
- The single 80/20 split varies widely with the seed (0.639 to 0.967); the CV mean is the stable measure.
- Shuffled labels: 0.682 on average, maximum 0.718 over 1000 permutations, against 0.826 observed; p = 0.001 (the smallest value 1000 permutations can give).
- Starter and input counts alone give 0.827; cell type alone gives 0.724.
- Fitting the scaler inside each training fold makes no difference (0.824 against 0.826).
- Note on Fig S2B: each box is a second 4-fold CV inside one outer test fold (about 75 brains), not the accuracy of that outer fold.

## Limitations

- Every source dataset used one strain only. All CVS-N2c brains come from three datasets (Graham 25, Pouchelon 41, Rancz 28); all SAD B19 brains come from the other ten. The classifier may therefore separate datasets (laboratory, imaging and counting method, brain region, starter cell mix) rather than strains. The shuffled-label test above breaks the link between dataset and label as well, so it does not address this, and a test within datasets is not possible because no dataset contains both strains. The higher input counts of CVS-N2c brains are consistent with a higher trans-synaptic yield of that strain, but these data cannot show it.
- The paper describes the cell-type feature as pyramidal or interneuron. The notebook uses all seven cell-type labels of the dataset (DAT, M/Tc, Pyr, interneuron, motorneuron, unknown, vGluT). All CVS-N2c brains have pyramidal or interneuron starter cells.

The full tables are in `figS2_seed_robustness_output.txt`.

## Files

- `figS2_seed_robustness.py`: the analysis.
- `figS2_seed_robustness_output.txt`: its full printed output for the run above.
- `provenance.json`: commit, command, package versions and master seed of that run (Python 3.10, scikit-learn 1.7.2, `dual=True` set explicitly to match older scikit-learn defaults).

The per-seed table (`figS2_seed_sweep.csv`) is not committed. To recreate it, and every number above, run from this folder:

```
python figS2_seed_robustness.py --entropy 160504944949277752278040396916041978942
```

This needs scikit-learn and PyTables (for the .h5 file) and takes about 4 minutes.
