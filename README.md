# MLSF

[Multi-Label Classification with Meta-Label-Specific Features](https://doi.org/10.1109/ICPR.2016.7899867)

MLSF groups related labels, learns a Lasso mask for each group and trains a classifier chain on the selected columns. MATLAB and GNU Octave can run the bundled example without external toolboxes.

## Run the bundled example

Run from this repository's root in MATLAB or GNU Octave. The enhanced presets need no external binary solver. Keep the legacy dependencies in `func/` off the search path.

~~~matlab
test_mlsf
addpath('benchmarks')
names = {'medical'};
[R,C] = reproduce_mlsf('data','','rank13',names,'recorded');
disp(C.delta)
disp([C.hits C.total])
~~~

The six columns of `R` are exact match, Hamming score, Macro-F1, Micro-F1, fit seconds and prediction seconds. Higher is better for the four scores. `C.delta` subtracts the published mean from each observed score. Reference values are read only after fitting and scoring.

## Train and predict

Use N rows of features in `X`, binary labels of shape L by N in `Y`, and D matching feature columns in `Xt`. Each output column contains the predictions for one test example.

Group related labels, learn a sparse feature set per group and fit masked classifiers. The enhanced variant uses calibrated ridge and hinge chains. The published configuration used binary relevance with linear LIBSVM. The feature budget is enforced separately for each group. Different groups may use different columns, so their union may cover the input.

V13 pools label evidence when ranking nonzero Lasso coefficients on small continuous designs with one group. It regularizes the kernel fit and checks an alternative threshold against a training holdout. On binary inputs it reuses training counts and validation scores. A compact masked ridge candidate can help recover positives that the hinge decision misses. These changes keep the per-group feature cap. The V13 option below enables the earlier enhancements as well.

~~~matlab
o = struct('enhance',true,'v13',true,'maxFeatureFraction',0.50);
m = MLSF_train(X,Y,o);
[P,scores,ranking] = MLSF_predict(m,Xt,512);
disp(m.sparsity)
~~~

Use `rank13` for a 50% cap or `qrank13` for a 25% cap. The benchmark evaluates the first output of `MLSF_predict`. Ranking calibration is enabled by default. Set `o.rankCalibration=false` before training to omit optional ranking work. The original `MLSF(X,Y,Xt,opts)` call remains available.

The experiment uses `ceil(L/10)` groups. It draws 8,000 examples each from Mediamill, Corel16k1 and Corel16k2 before assigning folds, once per split seed. All other datasets use every row.

## Reproduce the published-table comparison

The [data guide](benchmarks/datasets.md) documents the sources, checksums and preprocessing differences. The [reference file](benchmarks/paper_targets.csv) lists ICPR 2016, Table II, with printed page numbers. Prepare the 12 datasets in a new directory with Python, NumPy and SciPy.

~~~sh
python3 benchmarks/fetch_data.py --suite MLSF --out prepared --cache raw
~~~

~~~matlab
addpath('benchmarks')
seeds = [1 23 347 811 1559];
[R,C] = reproduce_mlsf('prepared','','rank13',[],'recorded',seeds);
[Q,Cq] = reproduce_mlsf('prepared','','qrank13',[],'recorded',seeds);
disp([C.hits C.total])
~~~

Each row averages five folds over all specified split seeds. All labels are included in Macro-F1. A zero denominator contributes zero. Pass a new output directory as the second argument to save detailed records containing test indices, labels and predictions. Keep those records private. The recorded plans enable the same splits across runtimes. They are independently generated because the papers did not provide the historical indices.

Comparisons are descriptive. Development used public benchmarks including the splits from seeds 1 and 23. The other splits have also appeared in prior evaluation rounds. The datasets, solver, hardware and random partitions can differ from the publication. Genbase excludes the protein ID. RCV1 has binary inputs here. Local measurements used Octave 9.4 and a single BLAS thread per process. Run each project in a separate session to keep the metric function signatures isolated.

## Measured results

[MATLAB R2026b benchmark](https://github.com/futuresun912/MLSF/actions/runs/50971639608) runs both versions on the same five recorded five-fold plans, alternating version order across datasets and seeds. Each count is the number of dataset and metric means at least as high as the published figure, before rounding. The Octave column is an independent run of the same code on the same plans. Different internal random draws and floating-point computations can change results.

| Preset | MATLAB V12 | MATLAB V13 | V13 excluding seeds 1 and 23 | Octave V13 | Faster datasets in MATLAB | Total time in MATLAB, V12 → V13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank13` | 43/48 | **44/48** | 43/48 | 45/48 | 8/12 | 231.48 s → 226.76 s |
| `qrank13` | 39/48 | **44/48** | 43/48 | 43/48 | 9/12 | 130.02 s → 128.62 s |

Times include training, calibration and prediction. The two versions ran on the same runner. Small timing changes can reflect measurement noise. The workflow runs on demand from Actions under **Published benchmark**. Its log emits one `PAPER_ROW` per fold.

Relative to V12, `rank13` improved 12 directly comparable means, tied 28 within 1e-12 and declined on 8. Relative to V12, `qrank13` improved 16 directly comparable means, tied 28 within 1e-12 and declined on 4. The counts above use the same preset for all datasets within each row. The subset excluding seeds 1 and 23 checks sensitivity to the split. It reuses public data.

The primary comparison uses the 50% cap. It gained a Hamming score match on Emotions, from 0.79287 to 0.80899 against 0.793. The 25% cap tests a separate sparsity setting. On Emotions, the 25% preset moved above all four published means. Its Micro-F1 rose from 0.65733 to 0.68257 against 0.665. Across 300 Octave folds per preset, the label-weighted mean fractions of columns retained by each label's group were 45.57% and 23.14%, respectively. The model-wide unions averaged 78.84% and 67.04%.

<details>
<summary>MATLAB rank13 scores and published means</summary>

Each cell shows the mean over 25 folds followed by the paper value. Bold cells meet the printed value using the unrounded mean.

| Dataset | Exact match | Hamming score | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| emotions | **0.34537** / 0.315 | **0.80899** / 0.793 | **0.68247** / 0.657 | **0.70117** / 0.665 |
| scene | **0.71890** / 0.637 | **0.91666** / 0.891 | **0.76852** / 0.699 | **0.76077** / 0.692 |
| yeast | **0.23211** / 0.212 | **0.80052** / 0.789 | **0.41859** / 0.346 | **0.66517** / 0.639 |
| genbase | 0.97675 / 0.982 | **0.99912** / 0.999 | 0.74579 / 0.769 | 0.99054 / 0.993 |
| medical | **0.70208** / 0.689 | 0.98983 / 0.990 | **0.39305** / 0.387 | **0.81898** / 0.815 |
| enron | **0.14818** / 0.122 | **0.94802** / 0.940 | **0.23823** / 0.221 | **0.58920** / 0.515 |
| rcv1s1 | **0.15650** / 0.128 | **0.97167** / 0.966 | **0.27978** / 0.255 | **0.44981** / 0.407 |
| rcv1s2 | **0.27660** / 0.214 | **0.97567** / 0.970 | **0.26761** / 0.240 | **0.46748** / 0.419 |
| mediamill | **0.08912** / 0.070 | **0.96843** / 0.968 | **0.13164** / 0.029 | **0.58803** / 0.491 |
| bibtex | **0.23286** / 0.143 | **0.98697** / 0.984 | **0.35650** / 0.328 | **0.49015** / 0.423 |
| corel16k1 | **0.01188** / 0.008 | **0.98009** / 0.980 | **0.06043** / 0.047 | **0.16863** / 0.070 |
| corel16k2 | **0.01035** / 0.007 | **0.98115** / 0.981 | **0.06200** / 0.051 | **0.17839** / 0.076 |

</details>

<details>
<summary>MATLAB qrank13 scores and published means</summary>

Each cell shows the mean over 25 folds followed by the paper value. Bold cells meet the printed value using the unrounded mean.

| Dataset | Exact match | Hamming score | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| emotions | **0.31772** / 0.315 | **0.79707** / 0.793 | **0.66049** / 0.657 | **0.68257** / 0.665 |
| scene | **0.65550** / 0.637 | **0.89648** / 0.891 | **0.70944** / 0.699 | **0.70425** / 0.692 |
| yeast | **0.22176** / 0.212 | **0.79435** / 0.789 | **0.40254** / 0.346 | **0.65297** / 0.639 |
| genbase | 0.97675 / 0.982 | **0.99912** / 0.999 | 0.74579 / 0.769 | 0.99054 / 0.993 |
| medical | **0.71250** / 0.689 | **0.99021** / 0.990 | **0.39222** / 0.387 | **0.82442** / 0.815 |
| enron | **0.14712** / 0.122 | **0.94688** / 0.940 | 0.21980 / 0.221 | **0.58130** / 0.515 |
| rcv1s1 | **0.15383** / 0.128 | **0.97145** / 0.966 | **0.26755** / 0.255 | **0.45400** / 0.407 |
| rcv1s2 | **0.26513** / 0.214 | **0.97555** / 0.970 | **0.25214** / 0.240 | **0.46132** / 0.419 |
| mediamill | **0.08790** / 0.070 | **0.96804** / 0.968 | **0.12301** / 0.029 | **0.57986** / 0.491 |
| bibtex | **0.22986** / 0.143 | **0.98692** / 0.984 | **0.34388** / 0.328 | **0.48452** / 0.423 |
| corel16k1 | **0.00988** / 0.008 | **0.98039** / 0.980 | **0.05004** / 0.047 | **0.14584** / 0.070 |
| corel16k2 | **0.00893** / 0.007 | **0.98154** / 0.981 | **0.05395** / 0.051 | **0.15693** / 0.076 |

</details>

## Citation

```bibtex
@inproceedings{sun2016mlsf,
  author    = {Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  title     = {Multi-Label Classification with Meta-Label-Specific Features},
  booktitle = {2016 23rd International Conference on Pattern Recognition ({ICPR})},
  year      = {2016},
  pages     = {1612--1617},
  publisher = {IEEE},
  address   = {Cancun, Mexico},
  doi       = {10.1109/ICPR.2016.7899867},
  url       = {https://doi.org/10.1109/ICPR.2016.7899867}
}
```
