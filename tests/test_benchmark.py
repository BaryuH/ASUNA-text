import pytest

from scripts.benchmark import metrics


def test_precision_recall_and_mrr_use_different_denominators():
    value = metrics(['wrong', 'a', 'b', 'other', 'third', 'c'], {'a', 'b', 'c'})
    assert value['hit_at_1'] == 0
    assert value['hit_at_5'] == 1
    assert value['precision_at_5'] == pytest.approx(2 / 5)
    assert value['recall_at_5'] == pytest.approx(2 / 3)
    assert value['mrr_at_50'] == pytest.approx(1 / 2)
    assert value['first_relevant_rank'] == 2


def test_relevant_beyond_top_five_counts_for_mrr_not_hit():
    value = metrics(['a', 'b', 'c', 'd', 'e', 'correct'], {'correct'})
    assert value['hit_at_5'] == 0
    assert value['precision_at_5'] == value['recall_at_5'] == 0
    assert value['mrr_at_50'] == pytest.approx(1 / 6)
    assert value['first_relevant_rank'] == 6


def test_no_relevant_result_and_invalid_rankings():
    value = metrics(['wrong'], {'correct'})
    assert value['mrr_at_50'] == 0 and value['first_relevant_rank'] is None
    with pytest.raises(ValueError):
        metrics(['a', 'a'], {'a'})
    with pytest.raises(ValueError):
        metrics(['a'], set())
