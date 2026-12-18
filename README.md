# 🔭 Finding Unusual Signals from Outer Space

### SETI anomaly detection with unsupervised machine learning

**Tigran Arzumanyan** developed this final project for the **Machine Learning** course at the **French University in Armenia (UFAR)** in the 2026–2027 academic year, under the supervision of **[Dr. Varazdat Avetisyan](https://www.linkedin.com/in/varazdat-avetisyan-phd-66346650/)**.

[![Open SETI Explorer](https://img.shields.io/badge/SETI_Explorer-Open-087F80?style=for-the-badge)](https://seti-explorer.navybatch17.chatgpt.site/)
[![View notebook](https://img.shields.io/badge/Notebook-Jupyter-C5551F?style=for-the-badge)](SETI_Anomaly_Detection_Final.ipynb)
[![Read report](https://img.shields.io/badge/Report-PDF-315878?style=for-the-badge)](docs/SETI_Technical_Report_APA7.pdf)
[![View slides](https://img.shields.io/badge/Slides-PDF-315878?style=for-the-badge)](docs/SETI_Final_Presentation.pdf)
<!-- public-colab -->

[Overview](#overview) · [Dataset](#dataset) · [Methodology](#methodology) · [Results](#results) · [Run the project](#run-the-project) · [Files](#files) · [References](#references)

## Overview

**If an astronomer can inspect only 39 of 390 candidates, which ones should they review first?**

Three models ranked optical spectra from the Breakthrough Listen archive. All three put **18 candidates** on their shortlists. K-Means had the most consistent shortlist on validation. On the held-out targets, Isolation Forest gave the most consistent ranking across all 390 candidates.

[![The second-ranked candidate shows a narrow central peak across 39 optical observations. The teal line shows the median signal at each wavelength.](docs/figures/spectra.png)](https://seti-explorer.navybatch17.chatgpt.site/#signals)

The peak near the center appears across many observations of `KIC8462852t_A187911`. The relative peak feature accounts for **84.6%** of this candidate’s squared distance from its nearest cluster center. Establishing the physical source of that peak would require follow-up observations.

[Explore the signals](https://seti-explorer.navybatch17.chatgpt.site/#signals) · [Browse the 39 candidates](results/review_list.csv) · [Compare the models](https://seti-explorer.navybatch17.chatgpt.site/#results)

## Dataset

Nacho García’s [Anomalies from SETI](https://www.kaggle.com/datasets/nachogarcia/anomalies-from-seti) contains windows around peaks that an earlier processing step selected from Automated Planet Finder observations. Each window covers multiple wavelengths and observation times.

| What the data contain | Count |
|---|---:|
| Measurements from 2016 to 2019 | 2,446,937 |
| Exact duplicate rows removed | 118,696 |
| Measurements after cleaning | 2,328,241 |
| Candidate and observation-time pairs | 11,733 |
| Candidate windows used as model samples | 1,216 |
| Stellar identifiers | 67 |

For example, `GJ820A_A1` has 15 observations at 101 wavelengths. Those 1,515 measurements describe **one candidate**. The notebook preserves negative and extreme signal values and keeps the one incomplete window.

## Methodology

### Keeping stellar targets separate

The audit found **416,029 distinct measurements** shared by multiple candidate windows. A random split of rows or windows could put the same observation on both sides of the evaluation. The project groups candidates by stellar target, keeping two possible aliases together. No measurement key or timestamp crosses a split.

| Partition | Target groups | Candidates | Purpose |
|---|---:|---:|---|
| Training | 39 | 586 | Fit preprocessing and models |
| Validation | 13 | 240 | Select settings and the preferred method |
| Test | 14 | 390 | Evaluate the selected methods on unseen targets |

### Five features per candidate

Each observation produces a median signal level, a spectral interquartile range (IQR) and a peak contrast equal to the maximum minus the median. The five predictors summarize those quantities over time.

| Predictor | Calculation across observations |
|---|---|
| Typical level | Median of the spectrum medians |
| Spectral spread | Median of the spectrum IQRs |
| Relative peak | Median of peak contrast divided by the corresponding IQR |
| Level variability | Sample standard deviation of the spectrum medians |
| Peak variability | Sample standard deviation of the peak contrasts |

A signed logarithm compresses large values while retaining their sign. Each fit learns its own median and IQR from training data with `RobustScaler`. Identifiers, absolute wavelengths, timestamps and the historical anomaly score stay out of the predictors.

### Model selection

| Model | What increases the score | Settings compared |
|---|---|---|
| K-Means | Greater distance to the nearest centroid | 3, **5** or 8 clusters |
| Isolation Forest | Easier isolation by random splits | 50%, 75% or **100%** of training samples per tree |
| Local Outlier Factor (LOF) | Lower density than nearby training points | 10, 20 or **35** neighbors |

For each of the [nine configurations](results/validation_grid.csv), the reference model used all 39 training target groups. Each of 12 refits used 31 training groups sampled without replacement. All methods saw the same sequence of subsets. The primary criterion was the mean fraction of the top 24 validation candidates retained after each refit. Full-ranking Spearman correlation broke ties. The model settings in bold were fixed before test scoring.

## Results

**K-Means with five clusters** led on validation with 87.85% overlap. It retained an average of 31.7 of the original 39 test candidates across refits. The 81.20% figure measures shortlist stability. The dataset has no verified labels from which to calculate classification accuracy.

| Model | Validation overlap | Test overlap | Test overlap SD¹ | Test Spearman ρ |
|---|---:|---:|---:|---:|
| K-Means | **87.85%** | **81.20%** | 21.93 | 0.9372 |
| Isolation Forest | 86.46% | 80.56% | **8.07** | **0.9848** |
| LOF | 76.39% | 67.95% | 23.18 | 0.8417 |

¹ Sample standard deviation in percentage points across 12 refits. Spearman ρ compares each refit’s full ranking with its own model’s reference ranking.

![Number of reference candidates retained across twelve refits. In refit ten K-Means retained six, Isolation Forest retained twenty-two and LOF retained zero.](docs/figures/refits.png)

**Refit 10** shows why the averages need context. K-Means retained just 6 candidates, while Isolation Forest kept 22. Only five candidates from the K-Means shortlist returned in every refit. The [candidate-level results](results/test_rankings.csv) include each model’s score, shortlist membership and number of returns.

### Why the first three candidates stood out

| Rank | Candidate | Distance | Largest contributor | Share of squared distance | K-Means refits in top 39 |
|---:|---|---:|---|---:|---:|
| 1 | `HIP112774_A15949` | 9.919 | Relative peak | 98.0% | 12 of 12 |
| 2 | `KIC8462852t_A187911` | 8.813 | Relative peak | 84.6% | 12 of 12 |
| 3 | `HIP113944_A35250` | 6.171 | Spectral spread | 66.9% | 11 of 12 |

The K-Means shortlist covers 10 target groups, with 17 candidates from the combined KIC8462852 group. A reviewer who wants broad coverage may choose to inspect other targets before revisiting that group.

### Limits and next steps

The original extraction already favored peaks. Full-dataset exploration also informed the features. Results therefore describe the selected windows in this dataset and do not establish an extraterrestrial origin or a survey-wide detection rate. A next study could use calibrated spectra, expert-reviewed examples and fresh target splits. Holding the random seed fixed while changing the training targets would help explain the variation seen in refit 10.

## Run the project

### Repeat the model comparison without the raw download

Use Python 3.12 from the repository directory. On Ubuntu 24.04, install `python3-venv` if needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --check
python -m unittest discover -s tests -v
```

The [Python script](reproduce.py) reads the [five-feature table](data/candidate_features.csv), recreates the partitions, fits all nine configurations and checks its outputs against the six notebook tables. It writes its own CSVs under `reproduced/`. A successful run selects K-Means with five clusters and ranks `HIP112774_A15949` first. The modeling dependencies are NumPy, pandas, SciPy, scikit-learn and threadpoolctl.

### Rebuild the features and figures

1. Follow the [raw data instructions](data/README.md) and place `Anomalies.tsv` in `data/`.
2. With the virtual environment active, run the following commands.

   ```bash
   python -m pip install -r requirements-notebook.txt
   jupyter lab SETI_Anomaly_Detection_Final.ipynb
   ```

3. Choose **Restart Kernel and Run All Cells**. The notebook checks the input, generates the plots with Matplotlib and Seaborn, and rewrites the derived feature table, figures and results. Its saved outputs are also available directly on GitHub.

You can also open the notebook in [Google Colab](https://colab.research.google.com/) and upload `Anomalies.tsv` into the runtime’s Files panel before running the cells. The pinned local environment is the reference for exact comparisons.

## Files

| Resource | Contents |
|---|---|
| [Interactive SETI Explorer](https://seti-explorer.navybatch17.chatgpt.site/) | Browse spectra, candidate rankings and model comparisons |
| [Executed notebook](SETI_Anomaly_Detection_Final.ipynb) | Raw data checks, feature engineering, modeling and plots |
| Technical report · [PDF](docs/SETI_Technical_Report_APA7.pdf) · [Word](docs/SETI_Technical_Report_APA7.docx) | Methods, findings, limitations and references |
| Defense slides · [PDF](docs/SETI_Final_Presentation.pdf) · [PowerPoint](docs/SETI_Final_Presentation.pptx) | Fourteen slides for the project presentation |
| [Review list](results/review_list.csv) · [All test rankings](results/test_rankings.csv) | Individual scores, feature contributions and selection counts |
| [Model comparison](results/model_comparison.csv) · [Refits](results/test_refits.csv) | Summary statistics and all 36 test comparisons |
| [Validation grid](results/validation_grid.csv) · [Partitions](results/partitions.csv) | Nine configurations and the target group for every candidate |

## References

- Nacho García, [Anomalies from SETI](https://www.kaggle.com/datasets/nachogarcia/anomalies-from-seti) and [notes on spectral peak extraction](https://garcia-nacho.github.io/SETI/).
- Berkeley SETI Research Center, [Automated Planet Finder](https://seti.berkeley.edu/listen/apf.html).
- Lebofsky et al. (2019), [Breakthrough Listen public data and archiving](https://doi.org/10.1088/1538-3873/ab3e82).
- Liu, Ting and Zhou (2008), [Isolation Forest](https://doi.org/10.1109/ICDM.2008.17).
- Breunig et al. (2000), [LOF and density-based local outliers](https://doi.org/10.1145/342009.335388).

[Back to overview](#overview)
