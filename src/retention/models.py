"""Candidate models for P(cancels this month | still a member).

All share fit(members, end) - learn from months up to `end` - and predict(panel).
"""
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .config import SPIKE, DEMOGRAPHIC, SEED, MIN_COHORT_YEAR, period
from .panel import member_months, durations

T0 = period(MIN_COHORT_YEAR, 1)
MAX_T = 72


class Constant:
    """Same risk every month for everybody."""
    def fit(self, members, end):
        d = member_months(members, 0, end)
        self.h = d["y"].mean()
        return self

    def predict(self, d):
        return np.full(len(d), self.h)


class LifeTable:
    """Risk by membership month (the discrete Kaplan-Meier hazard). `window`
    limits it to the most recent calendar months so it can follow a trend.
    Ordinary months are shrunk towards the overall rate (prior of 200 member-months);
    the spike month is left as observed."""
    def __init__(self, window=None, prior=200):
        self.window, self.prior = window, prior

    def fit(self, members, end):
        d = member_months(members, 0 if self.window is None else end - self.window + 1, end)
        base = d.loc[d["tenure"] != SPIKE, "y"].mean()
        g = d.groupby("tenure")["y"].agg(["sum", "count"])
        self.h = ((g["sum"] + self.prior * base) / (g["count"] + self.prior)).to_dict()
        if SPIKE in g.index:
            self.h[SPIKE] = g.loc[SPIKE, "sum"] / g.loc[SPIKE, "count"]
        self.base = base
        return self

    def predict(self, d):
        return d["tenure"].map(self.h).fillna(self.base).to_numpy()


class TwoRate:
    """Two numbers from the latest 12 months: the rate in the spike month and
    one flat rate for every other month."""
    def fit(self, members, end):
        d = member_months(members, end - 11, end)
        s = d["tenure"] == SPIKE
        self.spike, self.other = float(d.loc[s, "y"].mean()), float(d.loc[~s, "y"].mean())
        self.counts = [(int(d.loc[k, "y"].sum()), int(k.sum())) for k in (s, ~s)]
        return self

    def predict(self, d):
        return np.where(d["tenure"] == SPIKE, self.spike, self.other)

    def risk_next(self, tenure, months):
        """P(cancels within the next `months` months) for a member who is still
        enrolled at the end of membership month `tenure`."""
        t = np.asarray(tenure)
        hits_spike = (t < SPIKE) & (t + months >= SPIKE)
        ordinary = months - hits_spike.astype(int)
        return 1 - (1 - self.other) ** ordinary * np.where(hits_spike, 1 - self.spike, 1.0)


class Cox:
    """Cox proportional hazards on joining date and demographics. With `window`
    it learns only from the latest months (members enter the risk set late)."""
    def __init__(self, window=None):
        self.window = window

    def _x(self, m):
        x = pd.DataFrame({"enrol_years": (m["enrol"].to_numpy() - T0) / 12})
        for c in DEMOGRAPHIC:
            for lv in self.levels[c][1:]:
                x[f"{c}={lv}"] = (m[c].to_numpy() == lv).astype(float)
        return x

    def fit(self, members, end):
        m = durations(members, end)
        self.levels = {c: sorted(m[c].unique()) for c in DEMOGRAPHIC}
        x = self._x(m).assign(duration=m["duration"].to_numpy() + 1, event=m["event"].to_numpy())
        entry = None
        if self.window:
            x["entry"] = np.maximum(0, end - self.window + 1 - m["enrol"].to_numpy())
            x = x[x["duration"] > x["entry"]]
            entry = "entry"
        self.model = CoxPHFitter(penalizer=0.01).fit(x, "duration", "event", entry_col=entry)
        # Breslow baseline hazard, written out because the library's version counts
        # late entrants as at risk from month 0, which shrinks a windowed fit.
        risk = self.model.predict_partial_hazard(self._x(m).loc[x.index]).to_numpy()
        start = x["entry"].to_numpy() if self.window else np.zeros(len(x))
        stop, event = x["duration"].to_numpy(), x["event"].to_numpy()
        self.base = pd.Series({t: event[stop == t].sum() / risk[(start < t) & (stop >= t)].sum()
                               for t in range(1, int(stop.max()) + 1) if ((start < t) & (stop >= t)).any()})
        return self

    def predict(self, d):
        b = (d["tenure"] + 1).map(self.base).fillna(self.base.iloc[-12:].mean()).to_numpy()
        risk = self.model.predict_partial_hazard(self._x(d)).to_numpy()
        return 1 - np.exp(-b * risk)


def _history(members, end, window):
    return member_months(members, 0 if window is None else end - window + 1, end)


class _Logit:
    def __init__(self, window=None, month8=False):
        self.window, self.month8 = window, month8

    def fit(self, members, end):
        d = _history(members, end, self.window)
        self.m = self._model().fit(self._x(d), d["y"])
        return self

    def predict(self, d):
        return self.m.predict_proba(self._x(d))[:, 1]


class SmoothLogit(_Logit):
    """Discrete-time logistic hazard with a smooth curve in tenure, the usual
    default when no one has looked at the hazard first."""
    def _x(self, d):
        x = np.column_stack([np.minimum(d["tenure"], MAX_T), (d["enrol"] - T0) / 12])
        return np.column_stack([x, d["tenure"] == SPIKE]) if self.month8 else x

    def _model(self):
        prep = ColumnTransformer([("curve", SplineTransformer(n_knots=6, knots="quantile"), [0, 1])], remainder="passthrough")
        return make_pipeline(prep, StandardScaler(), LogisticRegression(C=10, max_iter=3000))


class SpikeLogit(_Logit):
    """Discrete-time logistic hazard: a flat background risk plus a separate
    risk in the spike month that can change with joining date (log scale, so
    growth levels off)."""
    def _x(self, d):
        s = (d["tenure"] == SPIKE).to_numpy().astype(float)
        yrs = np.log1p((d["enrol"].to_numpy() - T0) / 12)
        return np.column_stack([s, s * yrs, (1 - s) * yrs])

    def _model(self):
        return LogisticRegression(C=100, max_iter=3000)


class SmallBoosted:
    """LightGBM kept deliberately small: membership month and, optionally, the
    month-8 flag; latest 12 months. The default settings had the best average
    error on 2015-2017 among SMALL_SETTINGS."""
    def __init__(self, month8=True, trees=100, rate=0.05, leaves=2, min_rows=500):
        self.month8, self.params = month8, dict(n_estimators=trees, learning_rate=rate, num_leaves=leaves, min_child_samples=min_rows)

    def _x(self, d):
        x = pd.DataFrame({"tenure": d["tenure"].to_numpy()})
        return x.assign(month8=(x["tenure"] == SPIKE).astype(int)) if self.month8 else x

    def fit(self, members, end):
        d = _history(members, end, 12)
        self.m = LGBMClassifier(**self.params, random_state=SEED, verbose=-1).fit(self._x(d), d["y"])
        return self

    def predict(self, d):
        return self.m.predict_proba(self._x(d))[:, 1]


class Boosted:
    """LightGBM on tenure, joining date and demographics."""
    def __init__(self, window=None, month8=False):
        self.window, self.month8 = window, month8

    def _x(self, d):
        x = pd.DataFrame({"tenure": d["tenure"].to_numpy(), "enrol": d["enrol"].to_numpy(),
                          "enrol_month": d["enrol"].to_numpy() % 12, "calendar_month": d["p"].to_numpy() % 12})
        if self.month8:
            x["month8"] = (d["tenure"].to_numpy() == SPIKE).astype(int)
        for c in DEMOGRAPHIC:
            x[c] = pd.Categorical(d[c], categories=self.levels[c])
        return x

    def fit(self, members, end):
        d = _history(members, end, self.window)
        self.levels = {c: sorted(d[c].unique()) for c in DEMOGRAPHIC}
        self.m = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=500,
                                reg_lambda=5, random_state=SEED, verbose=-1).fit(self._x(d), d["y"])
        return self

    def predict(self, d):
        return self.m.predict_proba(self._x(d))[:, 1]


# Two-leaf trees without the month-8 flag are left out: they cannot isolate one month.
SMALL_SETTINGS = [(f, n, r, l, k) for f in (True, False) for n, r in ((50, 0.05), (100, 0.05), (50, 0.1))
                  for l in (2, 3, 4) for k in (500, 1000) if f or l > 2]

# "recent" = learns only from the last 12 months; "+ month 8" = told which month
# is special. The two-rate model uses both, so its rivals get both where they can
# take them; Cox and Kaplan-Meier estimate each month separately and need no flag.
CANDIDATES = {
    "Two rates (recent + month 8)": TwoRate,
    "Small LightGBM (recent + month 8)": SmallBoosted,
    "LightGBM (recent + month 8)": lambda: Boosted(12, True),
    "Smooth logistic (recent + month 8)": lambda: SmoothLogit(12, True),
    "Cox (recent)": lambda: Cox(12),
    "Kaplan-Meier (recent)": lambda: LifeTable(12),
    "Spike logistic (all history + month 8)": SpikeLogit,
    "LightGBM (all history)": Boosted,
    "Kaplan-Meier (all history)": LifeTable,
    "Cox (all history)": Cox,
    "Smooth logistic (all history)": SmoothLogit,
    "Constant rate": Constant,
}
