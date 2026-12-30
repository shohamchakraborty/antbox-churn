import numpy as np
import pandas as pd
import pytest
from src.stretch import breakeven_grid, key_numbers, psi


def test_psi_is_zero_for_identical_data_and_large_for_a_shift():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0)
    assert psi(x, x + 2) > .25
    assert psi(np.array([0, 1] * 50), np.array([1] * 100)) > .25


def test_break_even_save_rate_really_breaks_even():
    n = 40
    test = pd.DataFrame({"recency": range(n), "p_churn": .5, "spend_90": np.arange(n) * 100. + 500,
                         "churned": [1, 0] * (n // 2)})
    k = key_numbers(test)
    grid = breakeven_grid(test)
    slope = (grid.loc[.30, .30] - grid.loc[.30, .20]) / .10
    assert grid.loc[.30, .20] + slope * (k.break_even_save_rate - .20) == pytest.approx(0)
