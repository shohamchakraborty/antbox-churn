"""The proof of zero leakage.

Main check: delete every raw row dated on or after the cutoff, rerun the whole pipeline from the
raw data, and require the features to be identical. If any feature used the future, they differ.
"""
import pandas as pd
import pytest
from src import config as c
from src.backtest import churned, features, folds
from src.clean import clean, load_raw

needs_data = pytest.mark.skipif(not (c.RAW_ZIP.exists() or (c.INTERIM / "raw.pkl").exists()),
                                reason="run python -m src.download first")
D = pd.Timestamp


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def full(raw):
    return clean(raw)


@needs_data
@pytest.mark.parametrize("cutoff", c.CUTOFFS, ids=lambda t: str(t.date()))
def test_features_unchanged_when_future_is_deleted(raw, full, cutoff):
    sales, links, _ = clean(raw[raw.InvoiceDate < cutoff].reset_index(drop=True))
    pd.testing.assert_frame_equal(features(full[0], full[1], cutoff),
                                  features(sales, links, cutoff))


def toy():
    sales = pd.DataFrame({
        "row_id": [0, 1, 2], "invoice": ["1", "2", "3"], "stock_code": ["X", "X", "X"],
        "customer_id": [7, 7, 8], "country": ["United Kingdom"] * 3,
        "date": [D("2011-05-01"), D("2011-05-20"), D("2011-05-25")],
        "quantity": [10, 5, 1], "value": [10000, 5000, 1000]})
    links = pd.DataFrame({"cancel_row": [9], "sale_row": [1], "customer_id": [7],
                          "cancel_date": [D("2011-06-10")], "quantity": [5], "value": [5000]})
    return sales, links


def test_late_cancellation_is_invisible_before_it_happens():
    sales, links = toy()
    before = features(sales, links, D("2011-06-01")).loc[7]
    after = features(sales, links, D("2011-06-15")).loc[7]
    assert (before.orders_180, before.spend_180, before.cancel_rate) == (2, 15, 0)
    assert (after.orders_180, after.spend_180) == (1, 10)
    assert after.cancel_rate == pytest.approx(1 / 3)


def test_purchase_on_the_cutoff_is_label_not_feature():
    sales, links = toy()
    t = D("2011-05-25")
    assert 8 not in features(sales, links, t).index
    assert churned(sales, links, t, pd.Index([8])).loc[8] == 0


def test_train_labels_end_before_test_starts():
    for train, test in folds():
        assert all(t + pd.Timedelta(days=c.HORIZON_DAYS) <= test for t in train)


def test_overlapping_horizons_are_rejected():
    with pytest.raises(AssertionError):
        folds([D("2011-01-01"), D("2011-02-01")])


@needs_data
def test_last_label_window_is_fully_observed(raw):
    assert c.CUTOFFS[-1] + pd.Timedelta(days=c.HORIZON_DAYS) <= raw.InvoiceDate.max()
