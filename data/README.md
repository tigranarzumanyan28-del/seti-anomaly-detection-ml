# Data and reproducibility

The [candidate feature table](candidate_features.csv) is enough for `python reproduce.py --check`. Its 1,216 rows each contain an identifier, a stellar target and five derived numerical predictors. The code uses the stellar target only to keep related windows together. The table omits the historical ranking score and the original spectra.

## Original observations

1. Use the original course copy of `Anomalies.tsv` or extract it from [Nacho García’s Anomalies from SETI on Kaggle](https://www.kaggle.com/datasets/nachogarcia/anomalies-from-seti). Kaggle may ask you to sign in.
2. Place the file here as `data/Anomalies.tsv`. Preserve its bytes, including line endings. It is comma-delimited despite its extension.
3. Run the [notebook](../SETI_Anomaly_Detection_Final.ipynb) from the repository root. It checks the SHA-256 digest before reading the table.

| Study input | Value |
|---|---|
| Size | 240,585,865 bytes |
| Measurements | 2,446,937 rows and 9 columns |
| SHA-256 | `dbed55bc2db652341ee23aa35313947d2a8464dc89d785ade3df911966542bd6` |

On Ubuntu you can check the file independently from the repository root.

```bash
sha256sum data/Anomalies.tsv
```

The fingerprint identifies the local study file. If another copy differs, check the download version and whether a spreadsheet editor or archive tool changed its contents. The full raw table stays local because of its size and unclear redistribution terms.

## Reading the results

The [test rankings](../results/test_rankings.csv) use descending K-Means distance. Within each model, higher scores indicate more unusual patterns. The three models use different scales. If scores tie, the candidate ID in ascending order decides which appears first.

- `*_top39` records membership in a model’s reference shortlist.
- `*_refits` counts the times a candidate entered that model’s top 39 across 12 refits.
- `models_in_top39` counts the reference shortlists that include the candidate, from zero to three.
- `largest_component_share` is the fraction of squared K-Means distance explained by the largest feature deviation.
- `target_group` normalizes capitalization and groups the possible aliases KIC8462852 and KIC8462852t.

The compact Python rerun regenerates the model scores, ranks, shortlist flags, refit counts, partitions and stability measures. The full notebook adds observation counts, wavelength counts and the feature-level explanations to the ranking tables. The comparison checks every column produced by the compact run.
