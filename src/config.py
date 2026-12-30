"""Every statistical choice lives here, so there is one place to read and defend them."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP = ROOT / "data/raw/online_retail_ii.zip"
RAW_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
RAW_SHA256 = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
INTERIM = ROOT / "data/interim"
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

# Codes that are fees, corrections, tests or vouchers, not products a customer chose.
NON_PRODUCT = {"POST", "DOT", "M", "C2", "C3", "D", "S", "BANK CHARGES", "ADJUST", "ADJUST2",
               "AMAZONFEE", "CRUK", "B", "TEST001", "TEST002", "GIFT"}
NON_PRODUCT_PREFIX = "GIFT_"

HORIZON_DAYS = 90
LOOKBACK_DAYS = 180
# 90 days apart, so label windows touch but never overlap. The last one is the latest
# cutoff that still has 90 complete days of data after it (data ends 9 Dec 2011, 12:50).
CUTOFFS = list(pd.date_range(end="2011-09-10", periods=6, freq="90D"))

# Who counts as active at a cutoff (evidence: reports/active_rule.csv)
ACTIVE_REPEAT_DAYS = 180
ACTIVE_SINGLE_DAYS = 90

WHOLESALE_QUANTILE = 0.99

# Brief's defaults. The brief is in $, the data in GBP; amounts are used 1:1.
COST, MARGIN, SAVE_RATE, BUDGET_SHARE = 15.0, 0.30, 0.25, 0.10
