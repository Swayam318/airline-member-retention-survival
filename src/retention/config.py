"""Paths, time design and column groups."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
REPORTS = ROOT / "reports"
SEED = 42


def period(year, month):
    """Calendar month as a single integer, so months can be subtracted."""
    return year * 12 + month - 1


def label(p):
    return f"{int(p) // 12}-{int(p) % 12 + 1:02d}"


# Time-based design: a model only ever learns from months before those it predicts.
VALID_END = period(2017, 12)      # models are chosen on years up to here ...
TEST_END = period(2018, 12)       # ... and tested on 2018
FLIGHTS_START = period(2017, 1)   # flight activity only exists from this month

SPIKE = 8                         # membership month with the cancellation spike (found on data to 2017-12)
LOOKBACK = 6                      # months of flight history used as behaviour features
MIN_COHORT_YEAR = 2013            # 2012 joiners have no recorded cancellations (see data.integrity_report)
DEMOGRAPHIC = ["Gender", "Education", "Marital Status", "Province"]
