"""Fast checks for the repository's derived results. No raw observations needed."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from reproduce import FEATURES, NAMES, REFITS, load_features, partition, resamples, top

RESULTS = Path(__file__).resolve().parents[1] / "results"


class StudyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.groups = load_features()
        cls.parts, cls.labels = partition(cls.x, cls.groups)
        cls.ranked = pd.read_csv(RESULTS / "test_rankings.csv", index_col="anomaly.id")
        cls.review = pd.read_csv(RESULTS / "review_list.csv", index_col="anomaly.id")
        cls.trials = pd.read_csv(RESULTS / "test_refits.csv")
        cls.summary = pd.read_csv(RESULTS / "model_comparison.csv", index_col="model")

    def test_five_predictors_and_no_scores_or_identifiers(self):
        self.assertEqual(self.x.shape, (1216, 5))
        self.assertListEqual(list(self.x), FEATURES)
        self.assertTrue(set(FEATURES).isdisjoint({"star", "anomaly.id", "time", "wl", "anomaly.score"}))

    def test_partition_membership_and_aliases(self):
        saved = pd.read_csv(RESULTS / "partitions.csv", index_col="anomaly.id")
        pd.testing.assert_frame_equal(self.labels, saved)
        self.assertEqual([len(self.parts[s]) for s in ("train", "validation", "test")], [586, 240, 390])
        self.assertEqual(self.groups.nunique(), 66)
        self.assertTrue(self.labels.groupby("target_group").partition.nunique().eq(1).all())
        self.assertEqual(set(self.parts["test"].index), set(self.ranked.index))

    def test_refits_draw_whole_training_targets(self):
        train = self.parts["train"]
        samples = resamples(train, self.groups)
        self.assertEqual(len(samples), REFITS)
        for sample in samples:
            targets = self.groups.loc[sample.index].unique()
            self.assertEqual(len(targets), 31)
            self.assertTrue(sample.index.isin(train.index).all())
            self.assertEqual(set(sample.index), set(self.groups[self.groups.isin(targets)].index))

    def test_deterministic_ties(self):
        scores = pd.Series([1.1, 2.0, 2.0], index=["A", "C", "B"])
        self.assertEqual(list(top(scores, 2)), ["B", "C"])

    def test_validation_precedes_testing(self):
        grid = pd.read_csv(RESULTS / "validation_grid.csv")
        self.assertEqual(len(grid), 9)
        ranked = grid.sort_values(["mean_top_overlap", "mean_spearman", "parameter", "model"],
                                  ascending=[False, False, True, True])
        chosen = ranked.drop_duplicates("model").set_index("model")
        self.assertEqual(chosen.index[0], "K-Means")
        self.assertEqual(chosen.parameter.to_dict(), {"K-Means": 5, "Isolation Forest": 1.0, "LOF": 35})
        self.assertEqual(self.summary.parameter.to_dict(), chosen.parameter.to_dict())

    def test_reference_lists_and_intersection(self):
        pd.testing.assert_frame_equal(self.ranked.head(39), self.review)
        self.assertEqual(self.review.index[0], "HIP112774_A15949")
        self.assertEqual(self.review.target_group.nunique(), 10)
        self.assertTrue(self.ranked.largest_component_share.between(0, 1).all())
        for prefix in NAMES.values():
            ids = top(self.ranked[prefix + "_score"], 39)
            self.assertEqual(set(ids), set(self.ranked.index[self.ranked[prefix + "_top39"]]))
        self.assertEqual(self.ranked.models_in_top39.eq(3).sum(), 18)
        self.assertEqual(self.ranked.models_in_top39.gt(0).sum(), 68)

    def test_overlap_reconstructed_from_individual_candidates(self):
        for name, prefix in NAMES.items():
            runs = self.trials[self.trials.model == name]
            self.assertEqual(len(runs), REFITS)
            counts = self.ranked[prefix + "_refits"]
            self.assertTrue(counts.between(0, REFITS).all())
            self.assertEqual(counts.sum(), 39 * REFITS)
            overlap = counts[self.ranked[prefix + "_top39"]].sum() / (39 * REFITS)
            self.assertAlmostEqual(overlap, runs.top_overlap.mean())
            s = self.summary.loc[name]
            np.testing.assert_allclose([overlap, runs.top_overlap.std(), runs.spearman.mean()],
                                       [s.test_top_overlap, s.test_overlap_sd, s.test_spearman])
        self.assertEqual(self.review.kmeans_refits.eq(REFITS).sum(), 5)


if __name__ == "__main__":
    unittest.main()
