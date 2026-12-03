import numpy as np
import pytest

from sunnynui import evaluate


def test_perfect_predictions():
    m = evaluate.compute(["sunny", "nui", "sunny"], [0.9, 0.1, 0.8])
    assert m["acc"] == 1 and m["bal_acc"] == 1 and m["auc"] == 1


def test_recall_per_cat():
    m = evaluate.compute(["sunny", "sunny", "nui", "nui"], [0.9, 0.2, 0.1, 0.4])
    assert m["recall_sunny"] == 0.5 and m["recall_nui"] == 1.0


def test_coverage_drops_the_least_confident():
    y = np.array([1, 1, 1, 0])
    p = np.array([0.99, 0.98, 0.97, 0.55])  # the only error is the least confident
    assert evaluate.coverage_accuracy(y, p, 1.0) == 0.75
    assert evaluate.coverage_accuracy(y, p, 0.75) == 1.0


def test_coverage_ties_do_not_depend_on_order():
    y = np.array([1, 0, 1, 0])
    p = np.full(4, 0.7)
    assert evaluate.coverage_accuracy(y, p, 0.5) == evaluate.coverage_accuracy(y[::-1], p, 0.5)


def test_rejects_together_label():
    with pytest.raises(ValueError):
        evaluate.compute(["together"], [0.5])


def test_aggregate_mean_std():
    agg = evaluate.aggregate([{"acc": 0.5}, {"acc": 1.0}])
    assert agg["acc_mean"] == 0.75 and agg["acc_std"] == 0.25
