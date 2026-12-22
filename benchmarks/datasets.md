# Benchmark data

The shared preparation script covers 18 CLMLC datasets, 12 MLSF datasets and 13 oCC datasets, with 21 distinct datasets overall. Use the command for the study you want to reproduce from its repository root.

## Prepare MATLAB files

Install NumPy and SciPy for this optional step. Birds also requires the system libarchive library with RAR support and the libarchive-c Python package. Tested with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, libarchive-c 5.3 and libarchive 3.7.4. MATLAB training and prediction do not require Python.

~~~sh
python -m pip install numpy scipy libarchive-c
python benchmarks/fetch_data.py --suite CLMLC --out prepared --cache raw
python benchmarks/fetch_data.py --suite MLSF --out prepared --cache raw
python benchmarks/fetch_data.py --suite oCC --out prepared --cache raw
~~~

To get a subset, append lowercase dataset names such as `medical scene`. To prepare all 21, omit the suite and names. To reuse a populated cache without network access, add `--offline`. The script checks the SHA-256 of each input before parsing, validates the dataset counts, and refuses to overwrite files containing different matrices. Use separate directories for raw and prepared files. Keep them outside version control.

Each new `prepared/<name>.mat` contains double-precision `data` (N examples by D input features) and binary double-precision `target` (L labels by N examples). Binary feature matrices use sparse storage. The script preserves original row order, duplicate examples and examples with no positive labels. There is no sampling, normalization or learned transformation at this stage. MLSF uses 8,000-row samples of Mediamill, Corel16k1 and Corel16k2 for comparison with ICPR 2016 Table II. The benchmark must perform that sampling separately.

## Sources

- The [MLC toolbox at the pinned revision](https://github.com/futuresun912/MLC_toolbox/tree/b8f081678669539c90b90ac78e957cb7c7306eec/dataset/matfile) provides 20 MAT files. The original downloads match the bundled examples byte for byte (Medical for MLSF, Corel5k for CLMLC, Medical and Scene for oCC).
- [MEKA LanguageLog](https://downloads.sourceforge.net/project/meka/Datasets/LLOG-F.arff) declares `LangLog: -C 75`. Its first 75 columns are labels. The script reconstructs this exact column order from the toolbox `languagelog.mat` by joining `data` and the transpose of `target`. It then takes the first 75 columns as labels and the remaining 1,004 columns as features. The uncorrected split includes label columns in the inputs and counts 23,266 positives. The corrected matrices have 1,723 positives. The joined table was verified entry by entry against the MEKA file (SHA-256 `9cc0fbf7669d3bf4e9de3905459f320dbb96bddacccafee45d6f443ea59fdf42`).
- For [Birds from Mulan](https://downloads.sourceforge.net/project/mulan/datasets/birds.rar), the script concatenates the training and test ARFF files in that order and reads the last 19 columns as labels. It retains the location codes. The original train/test split is not used for cross-validation.
- The Rcv1s1 through Rcv1s4 inputs use the toolbox's 944 supplied binary feature columns. The upstream column selection procedure is unknown. The experiments cannot establish whether these columns were selected independently of the held-out labels.

[The preparation script](fetch_data.py) records every download checksum. Dataset terms remain with the respective providers. Consult their terms before redistribution.

## Input checks before any benchmark subsampling

Pos is the number of positive label assignments. Sets counts distinct label combinations, including the empty set if present. Empty counts examples with no positive labels.

| Name | Study | N | D | L | Pos | Sets | Empty |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bibtex | CLMLC + MLSF + oCC | 7395 | 1836 | 159 | 17762 | 2856 | 0 |
| birds | CLMLC + oCC | 645 | 260 | 19 | 654 | 133 | 294 |
| corel16k1 | CLMLC + MLSF + oCC | 13766 | 500 | 153 | 39353 | 4803 | 0 |
| corel16k2 | CLMLC + MLSF | 13761 | 500 | 164 | 39665 | 4868 | 0 |
| corel16k3 | CLMLC | 13760 | 500 | 154 | 38922 | 4812 | 0 |
| corel16k4 | CLMLC | 13837 | 500 | 162 | 39325 | 4860 | 0 |
| corel16k5 | CLMLC | 13847 | 500 | 160 | 39570 | 5034 | 0 |
| corel5k | CLMLC + oCC | 5000 | 499 | 374 | 17610 | 3175 | 0 |
| delicious | CLMLC + oCC | 16105 | 500 | 983 | 306317 | 15806 | 14 |
| emotions | MLSF + oCC | 593 | 72 | 6 | 1108 | 27 | 0 |
| enron | CLMLC + MLSF + oCC | 1702 | 1001 | 53 | 5750 | 753 | 0 |
| genbase | CLMLC + MLSF + oCC | 662 | 1185 | 27 | 829 | 32 | 0 |
| languagelog | oCC | 1460 | 1004 | 75 | 1723 | 304 | 207 |
| mediamill | MLSF | 43907 | 120 | 101 | 192118 | 6555 | 1730 |
| medical | CLMLC + MLSF + oCC | 978 | 1449 | 45 | 1218 | 94 | 0 |
| rcv1s1 | CLMLC + MLSF + oCC | 6000 | 944 | 101 | 17278 | 1028 | 0 |
| rcv1s2 | CLMLC + MLSF | 6000 | 944 | 101 | 15805 | 954 | 0 |
| rcv1s3 | CLMLC | 6000 | 944 | 101 | 15685 | 939 | 0 |
| rcv1s4 | CLMLC | 6000 | 944 | 101 | 13599 | 717 | 0 |
| scene | CLMLC + MLSF + oCC | 2407 | 294 | 6 | 2585 | 15 | 0 |
| yeast | CLMLC + MLSF + oCC | 2417 | 103 | 14 | 10241 | 198 | 0 |

## Comparability

The papers report related datasets. RCV1s1 is described as numeric in the oCC paper, while the available features are binary. Corel16k2 has different reported cardinalities in ECAI (2.882) and ICPR (2.867). The full MLSF inputs for Corel16k1, Corel16k2 and Mediamill are subsampled once per seed before fold assignment.

[Table 2.1 of Lu Sun's dissertation](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/70270/Lu_Sun.pdf#page=26) and the available files differ in several respects. Genbase has 1,185 input columns after the unique protein identifier is excluded (1,186 in the table). Emotions has 1,108 positive assignments, giving 1.868 labels per instance to three decimals (1.869 in the table). Corel16k1 has 153 labels as in Table 2.1, while [Table 8.4](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/70270/Lu_Sun.pdf#page=123) lists 164. The numbers of distinct label sets for LanguageLog, Rcv1s1, Rcv1s2, Bibtex, Corel16k1, Corel16k2, Corel5k and Delicious also differ from Table 2.1. These benchmarks do not reconstruct the original split indices or guarantee the same input versions.

Random cross-validation can place identical feature rows in training and testing. In Genbase, 456 rows repeat an earlier feature vector and 455 repeat both features and labels. In Delicious, those counts are 3,724 and 185. Of the 207 LanguageLog rows with no labels, 204 repeat earlier examples. Scores on random splits should be interpreted with that overlap in mind.
