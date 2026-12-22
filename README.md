# MLSF

[Multi-Label Classification with Meta-Label-Specific Features](https://doi.org/10.1109/ICPR.2016.7899867)

MLSF groups related labels, learns a Lasso mask for each group and trains a classifier chain on the selected columns. MATLAB and GNU Octave can run the bundled example without external toolboxes.

## Run the bundled example

Run from this repository's root in MATLAB or GNU Octave. The enhanced presets need no external binary solver. Keep the legacy dependencies in `func/` off the search path.

~~~matlab
test_mlsf
addpath('benchmarks')
names = {'medical'};
[R,C] = reproduce_mlsf('data','','rank12',names,'recorded');
disp(C.delta)
disp([C.hits C.total])
~~~

The six columns of `R` are exact match, Hamming score, Macro-F1, Micro-F1, fit seconds and prediction seconds. Higher is better for the four scores. `C.delta` subtracts the published mean from each observed score. Reference values are read only after fitting and scoring.

## Train and predict

Use N rows of features in `X`, binary labels of shape L by N in `Y`, and D matching feature columns in `Xt`. Each output column contains the predictions for one test example.

Group related labels, learn a sparse feature set per group and fit masked classifiers. The enhanced variant uses calibrated ridge and hinge chains. The published configuration used binary relevance with linear LIBSVM. The feature budget is enforced separately for each group. Different groups may use different columns, so their union may cover the input.

V12 merges repeated binary design and target rows in compact hinge fits, scaling their dual bounds by multiplicity. On sparse binary inputs with weak holdout F1 it can blend Bernoulli evidence from the same selected columns. The candidate must reduce errors per positive on training holdout rows and pass the set and F1 checks. Inference does not require labels.

~~~matlab
o = struct('enhance',true,'v12',true,'maxFeatureFraction',0.50);
m = MLSF_train(X,Y,o);
[P,scores,ranking] = MLSF_predict(m,Xt,512);
disp(m.sparsity)
~~~

Use `rank12` for a 50% cap or `qrank12` for a 25% cap. The benchmark evaluates the first output of `MLSF_predict`. Ranking calibration is enabled by default. Set `o.rankCalibration=false` before training to omit optional ranking work. The original `MLSF(X,Y,Xt,opts)` call remains available.

The experiment uses `ceil(L/10)` groups. It draws 8,000 examples each from Mediamill, Corel16k1 and Corel16k2 before assigning folds, once per split seed. All other datasets use every row.

## Reproduce the published-table comparison

The [data guide](benchmarks/datasets.md) documents the sources, checksums and preprocessing differences. The [reference file](benchmarks/paper_targets.csv) lists ICPR 2016, Table II, with printed page numbers. Prepare the 12 datasets in a new directory with Python, NumPy and SciPy. Birds requires libarchive with RAR support and the Python package libarchive-c.

~~~sh
python3 benchmarks/fetch_data.py --suite MLSF --out prepared --cache raw
~~~

~~~matlab
addpath('benchmarks')
seeds = [1 23 347 811 1559];
[R,C] = reproduce_mlsf('prepared','','rank12',[],'recorded',seeds);
[Q,Cq] = reproduce_mlsf('prepared','','qrank12',[],'recorded',seeds);
disp([C.hits C.total])
~~~

Each row averages five folds over all specified split seeds. All labels are included in Macro-F1. A zero denominator contributes zero. Pass a new output directory as the second argument to save detailed records containing test indices, labels and predictions. Keep those records private. The recorded plans enable the same splits across runtimes. They are independently generated because the papers did not provide the historical indices.

Comparisons are descriptive. Development used public benchmarks including examples from seed 1. The datasets, solver, hardware and random partitions can differ from the publication. Genbase excludes the protein ID. RCV1 has binary inputs here. Local measurements used Octave 9.4 and a single BLAS thread per process. Run each project in a separate session to keep the metric function signatures isolated.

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
