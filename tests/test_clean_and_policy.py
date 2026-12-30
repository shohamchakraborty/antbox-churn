import pandas as pd
import pytest
from src import config as c
from src.clean import clean, customer_table, load_raw
from src.policy import choose, expected_value, outcome
from tests.test_no_leakage import needs_data


@needs_data
def test_totals_reconcile_and_one_row_per_customer():
    sales, links, rep = clean(load_raw())   # clean() itself asserts exact integer totals
    assert rep.rows.iloc[:-1].sum() == rep.rows.iloc[-1]
    assert rep.value.iloc[:-1].sum() == rep.value.iloc[-1]
    t = customer_table(sales, links)
    assert t.index.is_unique
    assert round(t.net_spend.sum() * 1000) == rep.value.iloc[-1]


def people():
    return pd.DataFrame({"recency": [80, 10, 5], "p_churn": [.9, .5, .4],
                         "spend_90": [100., 1000., 2000.], "churned": [1, 1, 0]})


def test_expected_value_matches_the_brief():
    assert expected_value(people(), 15, .3, .25).tolist() == pytest.approx([-8.25, 22.5, 45.0])


def test_policies_rank_as_described_and_respect_budget():
    df, a = people(), (15, .3, .25)
    assert choose(df, "A", 15, *a).tolist() == [True, False, False]
    assert choose(df, "B", 30, *a).tolist() == [True, True, False]
    assert choose(df, "C", 10_000, *a).tolist() == [False, True, True]  # never below zero
    assert choose(df, "C", 14, *a).sum() == 0


def test_profit_counts_only_real_leavers_but_all_costs():
    df = people()
    r = outcome(df, choose(df, "C", 30, 15, .3, .25), 15, .3, .25)
    assert r["net_profit"] == pytest.approx(1000 * .25 * .3 - 30)
