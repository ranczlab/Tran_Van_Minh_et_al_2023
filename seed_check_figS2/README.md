# Fig S2: does the rabies-strain classifier depend on the random seed?

The Fig S2 notebook (`figures/plot_figS2.ipynb`) sets every random seed to 42. Because 42 is a very common choice, we checked whether the reported classification accuracy (82%, main text) holds for other seeds. It does. The check also showed that strain and source dataset cannot be separated in these data, and that the published accuracy was computed on more brains than the Methods describe (see Limitations and Methods selection).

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
- The Methods (Section 4.12) state that the classifier used datasets with pyramidal or interneuron starter cells. The notebook uses all 301 brains, including 88 SAD B19 brains with other or unidentified starter cell types (DAT, M/Tc, motorneuron, unknown, vGluT). All CVS-N2c brains have pyramidal or interneuron starter cells. The analysis with the selection described in the Methods is below.

The full tables are in `figS2_seed_robustness_output.txt`.

## Methods selection and corrected Fig S2

`figS2_methods_selection.py` repeats the classification on the brains described in the Methods (pyramidal or interneuron starter cells; 213 brains, 94 CVS-N2c and 119 SAD B19), with starter and input numbers scaled inside each training fold, and draws a corrected Fig S2 (`figS2_methods_selection.png`).

- 4-fold CV accuracy: 0.758, median over 20 CV seeds (range 0.723-0.789). Always guessing SAD gives 0.559.
- Shuffled labels, same statistic: 0.542 on average, 95th percentile 0.578, maximum 0.615 over 1000 permutations; p = 0.001.
- In the figure, all four test folds lie above the 95th percentile of single test folds with shuffled labels (0.623).
- Starter and input counts alone give 0.803; cell type alone gives 0.610.
- No dataset contains both strains, as for the full set of brains.

![Corrected Fig S2](figS2_methods_selection.png)

Corrected Fig S2. Linear classification of rabies strain from starter cell type, starter cell number and input cell number, for brains with pyramidal or interneuron starter cells (n = 213 brains; 94 CVS-N2c, 119 SAD B19). Log starter and input numbers are scaled to 0-1 within each training fold (plotted on the 0-1 scale of all 213 brains). (A) The four test folds of one 4-fold stratified cross-validation, chosen as the one whose mean accuracy is closest to the median over 20 cross-validations. Colour and marker show the rabies strain; circles mark misclassified brains. (B) Accuracy of each test fold (dots) and their mean (line). Dashed line, accuracy of always predicting SAD B19; dotted line, 95th percentile of single test-fold accuracies with shuffled strain labels (1000 permutations of the same folds). The published Fig S2B showed a cross-validation inside each test fold instead of the test-fold accuracy.

The run's printed output is in `figS2_methods_selection_output.txt` and its provenance in `provenance_methods_selection.json` (Python 3.13, scikit-learn 1.9.1; run on a copy of the repository at the commit given there). To reproduce it, run from this folder:

```
python figS2_methods_selection.py --entropy 277733325117059701618177108286201941673
```

This needs scikit-learn, PyTables and matplotlib and takes about 5 minutes.

## Files

- `figS2_seed_robustness.py`: the analysis.
- `figS2_seed_robustness_output.txt`: its full printed output for the run above.
- `figS2_methods_selection.py`, `figS2_methods_selection_output.txt`, `figS2_methods_selection.png`, `provenance_methods_selection.json`: the analysis with the Methods selection and the corrected Fig S2 (see above).
- `provenance.json`: commit, command, package versions and master seed of the seed-robustness run (Python 3.10, scikit-learn 1.7.2, `dual=True` set explicitly to match older scikit-learn defaults).

The per-seed table (`figS2_seed_sweep.csv`) is not committed. To recreate it, and every number above, run from this folder:

```
python figS2_seed_robustness.py --entropy 160504944949277752278040396916041978942
```

This needs scikit-learn and PyTables (for the .h5 file) and takes about 4 minutes.
