import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import scipy.stats
import torch

from module.utils import metric
from module.utils.general_util import format_eval_summary

def _swap(scores, i, j):
    out = np.array(scores, dtype=float)
    out[[i, j]] = out[[j, i]]
    return out


class WeightedTauTest(unittest.TestCase):
    gt = np.arange(10, 0, -1, dtype=float)  # index 0 is the best model

    def test_head_errors_cost_more_than_tail_errors(self):
        head = metric._weighted_tau(self.gt, _swap(self.gt, 0, 1))
        tail = metric._weighted_tau(self.gt, _swap(self.gt, 8, 9))
        self.assertAlmostEqual(head, 0.8862, places=4)
        self.assertAlmostEqual(tail, 0.9840, places=4)

    def test_matches_model_spider(self):
        # Model Spider converts predictions to ranks where larger = better.
        rng = np.random.default_rng(0)
        for n in (2, 10, 50):
            gt, pred = rng.normal(size=n), rng.normal(size=n)
            ranks = np.argsort(np.argsort(pred))
            expected = scipy.stats.weightedtau(gt, ranks, rank=None)[0]
            self.assertAlmostEqual(metric._weighted_tau(gt, pred), expected)

    def test_perfect_and_reversed(self):
        self.assertAlmostEqual(metric._weighted_tau(self.gt, self.gt * 3 + 1), 1.0)
        self.assertAlmostEqual(metric._weighted_tau(self.gt, -self.gt), -1.0)

    def test_ties_do_not_depend_on_row_order(self):
        gt = np.array([3.0, 2.0, 2.0, 1.0])
        pred = np.array([0.9, 0.2, 0.7, 0.4])
        perm = np.array([0, 2, 1, 3])
        self.assertAlmostEqual(metric._weighted_tau(gt, pred), metric._weighted_tau(gt[perm], pred[perm]))

    def test_constant_inputs(self):
        for fn in (metric._weighted_tau, metric._kendall_tau_b):
            self.assertTrue(np.isnan(fn(np.ones(3), np.arange(3))))
            self.assertEqual(fn(np.arange(3), np.ones(3)), 0.0)

    def test_standard_tau_is_tau_b(self):
        # 5 concordant pairs, 1 pair tied in the truth: 5 / sqrt(5 * 6)
        tau = metric._kendall_tau_b([1, 2, 2, 3], [1, 2, 3, 4])
        self.assertAlmostEqual(tau, 5 / np.sqrt(30))


class AggregationTest(unittest.TestCase):
    def test_macro_and_size_weighted(self):
        self.assertAlmostEqual(metric._aggregate_tau([0.3, 0.9], [10, 100]), 0.6)
        self.assertAlmostEqual(metric._aggregate_tau([0.3, 0.9], [10, 100], "size_weighted"), 0.89459, places=5)

    def test_nan_groups_are_ignored(self):
        self.assertAlmostEqual(metric._aggregate_tau([0.3, float("nan")], [10, 100]), 0.3)
        self.assertTrue(np.isnan(metric._aggregate_tau([float("nan")], [5])))

    def test_unknown_option(self):
        with self.assertRaises(ValueError):
            metric._aggregate_tau([0.3], [10], "micro")


class _FakeModel:
    """Scores model i as scores[i] for every dataset."""

    def __init__(self, scores):
        self.scores = torch.tensor(scores, dtype=torch.float)

    def eval(self):
        return self

    def build_model_cache(self, **_):
        return {}

    def score_matrix(self, task_ids, *_, **__):
        return self.scores.unsqueeze(0).expand(len(task_ids), -1)

    def __call__(self, task_ids, ds_emb, model_ids, *_, **__):
        return self.scores[model_ids]


def _loader(names, values_by_dataset):
    rows = [
        {"task": "Image Classification", "dataset": d, "model": names[i], "value": v}
        for d, values in values_by_dataset.items() for i, v in values.items()
    ]
    ds = SimpleNamespace(
        origin_data=pd.DataFrame(rows),
        model2id={n: i for i, n in enumerate(names)},
        id2model=dict(enumerate(names)),
        task2id={"Image Classification": 0},
        dataset2id={d: i for i, d in enumerate(values_by_dataset)},
        dataset_vecs=np.zeros((len(values_by_dataset), 2), dtype=np.float32),
        get_num_models=lambda: len(names),
    )
    return SimpleNamespace(dataset=ds)


class EvaluatorTest(unittest.TestCase):
    def test_main_evaluator_uses_requested_aggregation(self):
        names = [f"m{i}" for i in range(6)]
        pred = [6, 5, 4, 3, 2, 1]
        loader = _loader(names, {
            "small": {0: 1.0, 1: 2.0},                            # tau = -1, 1 pair
            "large": {i: float(6 - i) for i in range(6)},         # tau = +1, 15 pairs
        })
        run = lambda **kw: metric.evaluate_ranking_mlp(_FakeModel(pred), loader, "cpu", [1], **kw)[0]
        self.assertAlmostEqual(run()["mean_weighted_tau"], 0.0)
        self.assertAlmostEqual(run(tau_aggregation="size_weighted")["mean_weighted_tau"], 14 / 16)

    def _fixed(self, values, **kw):
        names = metric._load_target_backbones("unused")
        return metric.evaluate_ranking_mlp_fixed_backbones(
            _FakeModel(list(range(10, 0, -1))), _loader(names, {"dtd": values}), "cpu", [1], "unused", **kw)

    def test_fixed_pool_reports_standard_tau_and_needs_all_candidates(self):
        pool = [f"backbone{c}" for c in "abcdefghij"]
        with mock.patch.object(metric, "_load_target_backbones", return_value=pool):
            full = {i: float(v) for i, v in enumerate(_swap(np.arange(10, 0, -1), 0, 1))}
            summary, stats = self._fixed(full)
            self.assertAlmostEqual(summary["mean_kendall_tau"], 43 / 45)  # one of 45 pairs is wrong
            self.assertNotIn("mean_weighted_tau", summary)
            self.assertNotIn("weightedtau", next(iter(stats.values())))
            self.assertIn("mean_kendall_tau=0.9556", format_eval_summary(summary, [1]))

            partial = {i: full[i] for i in range(8)}
            with self.assertRaisesRegex(ValueError, "Expected 10 candidates.*got 8"):
                self._fixed(partial)
            _, stats = self._fixed(partial, require_all_candidates=False)
            self.assertEqual(next(iter(stats.values()))["num_models"], 8)


class DatasetDescriptionTest(unittest.TestCase):
    def test_evaluators_pass_the_real_description_to_the_model(self):
        names = ["backbonea", "backboneb"]
        loader = _loader(names, {"new": {0: 2.0, 1: 1.0}})
        loader.dataset.dataset_vecs = np.array([[7.0]], dtype=np.float32)  # [UNK] dataset ID
        loader.dataset.dataset_desc_vecs = np.array([[0.25, 0.5]], dtype=np.float32)
        seen = []

        class Recorder(_FakeModel):
            def score_matrix(self, task_ids, ds_emb, *a, **k):
                seen.append(ds_emb)
                return super().score_matrix(task_ids)

            def __call__(self, task_ids, ds_emb, *a, **k):
                seen.append(ds_emb)
                return super().__call__(task_ids, ds_emb, *a, **k)

        args = (Recorder([2, 1]), loader, "cpu", [1])
        with mock.patch.object(metric, "_load_target_backbones", return_value=names), \
                mock.patch.object(metric, "_load_target_models_generic", return_value=names):
            runs = {
                "main": lambda: metric.evaluate_ranking_mlp(*args),
                "fixed": lambda: metric.evaluate_ranking_mlp_fixed_backbones(*args, "unused"),
                "target": lambda: metric.evaluate_ranking_mlp_target_models_all_datasets(*args, "unused"),
            }
            for name, run in runs.items():
                with self.subTest(evaluator=name):
                    seen.clear()
                    run()
                    self.assertEqual(len(seen), 1)
                    for row in seen[0].tolist():
                        self.assertEqual(row, [7.0, 0.25, 0.5])


if __name__ == "__main__":
    unittest.main()
