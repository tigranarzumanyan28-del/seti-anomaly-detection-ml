"""Recreate the SETI rankings from the five candidate features, without the raw file."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SEED = 42
REFITS = 12
FEATURES = [
    "median_level", "median_spectral_iqr", "median_relative_peak",
    "temporal_level_std", "temporal_peak_std",
]
GRID = {"K-Means": [3, 5, 8], "Isolation Forest": [0.5, 0.75, 1.0], "LOF": [10, 20, 35]}
NAMES = {"K-Means": "kmeans", "Isolation Forest": "isolation_forest", "LOF": "lof"}


def load_features():
    data = pd.read_csv(ROOT / "data/candidate_features.csv", index_col="anomaly.id",
                       float_precision="round_trip").sort_index()
    if list(data) != ["star", *FEATURES] or data.index.has_duplicates or len(data) != 1216:
        raise ValueError("Expected 1,216 unique candidates, a star identifier and five features.")
    if data.isna().any().any() or not np.isfinite(data[FEATURES]).all().all():
        raise ValueError("Missing or nonfinite values in the feature table.")
    groups = data.star.str.casefold().replace({"kic8462852t": "kic8462852"})
    return data[FEATURES], groups


def partition(x, groups):
    """Keep possible aliases together, then split groups 60/20/20 using fixed seeds."""
    def split(frame, fraction, seed):
        splitter = GroupShuffleSplit(n_splits=1, train_size=fraction, random_state=seed)
        left, right = next(splitter.split(frame, groups=groups.loc[frame.index]))
        return frame.iloc[left], frame.iloc[right]

    train, rest = split(x, 0.6, SEED)
    validation, test = split(rest, 0.5, SEED + 1)
    parts = {"train": train, "validation": validation, "test": test}
    labels = pd.concat([pd.Series(key, index=frame.index) for key, frame in parts.items()])
    if labels.groupby(groups).nunique().max() != 1:
        raise ValueError("A stellar target crosses partitions.")
    return parts, pd.DataFrame({"target_group": groups, "partition": labels}).sort_index()


def resamples(train, groups):
    group = groups.loc[train.index]
    targets = np.sort(group.unique())
    rng = np.random.default_rng(SEED)
    n = int(0.8 * len(targets))
    return [train.loc[group.isin(rng.choice(targets, n, replace=False))] for _ in range(REFITS)]


def signed_log(frame):
    return np.sign(frame) * np.log1p(np.abs(frame))


def score(name, setting, fit_data, unseen, seed):
    if name == "K-Means":
        model = KMeans(n_clusters=int(setting), n_init=10, random_state=seed)
    elif name == "Isolation Forest":
        model = IsolationForest(n_estimators=200, max_samples=float(setting),
                                random_state=seed, n_jobs=1)
    elif name == "LOF":
        model = LocalOutlierFactor(n_neighbors=int(setting), novelty=True)
    else:
        raise ValueError(f"Unknown model {name}")
    # Each refit learns its own scaling statistics from its training targets.
    pipe = make_pipeline(FunctionTransformer(signed_log), RobustScaler(), model)
    pipe.fit(fit_data)
    if name == "K-Means":
        values = pipe.transform(unseen).min(axis=1)
    else:
        values = -pipe.score_samples(unseen)
    return pd.Series(values, index=unseen.index)


def top(scores, k):
    # Ties, especially in LOF, are broken by increasing candidate ID.
    return scores.sort_index().sort_values(ascending=False, kind="stable").index[:k]


def evaluate(name, setting, train, samples, unseen):
    k = int(np.ceil(len(unseen) * 0.10))
    reference = score(name, setting, train, unseen, SEED)
    initial = top(reference, k)
    frequency = pd.Series(0, index=unseen.index)
    rows = []
    for i, subset in enumerate(samples, start=1):
        other = score(name, setting, subset, unseen, SEED + i)
        ids = top(other, k)
        frequency.loc[ids] += 1
        rows.append({"model": name, "repeat": i, "spearman": reference.corr(other, method="spearman"),
                     "top_overlap": len(initial.intersection(ids)) / k})
    return reference, frequency, pd.DataFrame(rows)


def select(train, samples, validation):
    """Select one setting per model without passing the test data into this function."""
    rows = []
    for name, settings in GRID.items():
        for setting in settings:
            scores, _, runs = evaluate(name, setting, train, samples, validation)
            rows.append({
                "model": name, "parameter": setting,
                "mean_top_overlap": runs.top_overlap.mean(), "sd_top_overlap": runs.top_overlap.std(),
                "mean_spearman": runs.spearman.mean(), "sd_spearman": runs.spearman.std(),
                "unique_scores": scores.nunique(),
            })
    grid = pd.DataFrame(rows).sort_values(
        ["mean_top_overlap", "mean_spearman", "parameter", "model"],
        ascending=[False, False, True, True], ignore_index=True,
    )
    selected = grid.drop_duplicates("model").sort_values(
        ["mean_top_overlap", "mean_spearman", "model"], ascending=[False, False, True],
    ).set_index("model")
    return grid, selected


def reproduce():
    x, groups = load_features()
    parts, labels = partition(x, groups)
    train, validation, test = parts.values()
    samples = resamples(train, groups)
    grid, chosen = select(train, samples, validation)
    winner = chosen.index[0]
    print(f"Selected on validation: {winner} ({chosen.iloc[0].parameter:g})")
    k = int(np.ceil(len(test) * 0.10))
    results = pd.DataFrame(index=test.index)
    runs, summary = [], []
    for name, setting in chosen.parameter.items():
        scores, counts, trials = evaluate(name, setting, train, samples, test)
        prefix = NAMES[name]
        results[prefix + "_score"] = scores
        results[prefix + "_top39"] = results.index.isin(top(scores, k))
        results[prefix + "_refits"] = counts
        runs.append(trials)
        summary.append({
            "model": name, "parameter": setting,
            "val_top_overlap": chosen.at[name, "mean_top_overlap"],
            "val_overlap_sd": chosen.at[name, "sd_top_overlap"],
            "val_spearman": chosen.at[name, "mean_spearman"],
            "test_top_overlap": trials.top_overlap.mean(), "test_overlap_sd": trials.top_overlap.std(),
            "test_spearman": trials.spearman.mean(), "test_spearman_sd": trials.spearman.std(),
            "test_unique_scores": scores.nunique(),
        })
    results["models_in_top39"] = results.filter(like="_top39").sum(axis=1)
    results = results.loc[top(results[NAMES[winner] + "_score"], len(results))]
    results.insert(0, "review_rank", np.arange(1, len(results) + 1))
    comparison = pd.DataFrame(summary)
    print(comparison[["model", "val_top_overlap", "test_top_overlap", "test_spearman"]]
          .round(5).to_string(index=False))
    print(f"First candidate: {results.index[0]} | Review size: {k} of {len(test)}")
    return {
        "partitions": labels.reset_index(),
        "validation_grid": grid,
        "model_comparison": comparison,
        "test_refits": pd.concat(runs, ignore_index=True),
        "test_rankings": results.reset_index(),
        "review_list": results.head(k).reset_index(),
    }


def check(tables):
    """Compare all regenerated columns, preserving rank order and allowing float roundoff."""
    for name, actual in tables.items():
        expected = pd.read_csv(ROOT / "results" / f"{name}.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(actual, expected[actual.columns], check_dtype=False,
                                      check_exact=False, rtol=1e-8, atol=1e-10, obj=name)
    print("All six regenerated tables agree with the notebook on their shared columns.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare against the saved notebook tables")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        tables = reproduce()
    if args.check:
        check(tables)
    output = ROOT / "reproduced"
    output.mkdir(exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    print("Wrote CSV files to reproduced/ without changing the notebook results.")


if __name__ == "__main__":
    main()
