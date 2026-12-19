"""Does flying behaviour identify who cancels, once membership month is known?

Tenure is held fixed by design: one test covers only members who are in the
spike month, the other only members outside it. Features use the LOOKBACK
months before the month being predicted.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SPIKE, LOOKBACK, FLIGHTS_START, VALID_END, TEST_END, DEMOGRAPHIC, SEED, label
from .evaluate import auc_ci
from .panel import member_months


def add_behaviour(d, activity):
    flights = activity["flights"]
    d = d[d["member"].isin(flights.index) & (d["tenure"] >= LOOKBACK)
          & (d["p"] - LOOKBACK >= FLIGHTS_START)].reset_index(drop=True)
    a = flights.to_numpy()
    r = flights.index.get_indexer(d["member"])
    c = (d["p"] - FLIGHTS_START).to_numpy()
    h = np.column_stack([a[r, c - k] for k in range(1, LOOKBACK + 1)])     # column 0 = last month
    d["flights_6m"] = h.sum(1)
    d["flights_last_month"] = h[:, 0]
    d["active_months"] = (h > 0).sum(1)
    d["trend"] = h[:, :3].sum(1) - h[:, 3:].sum(1)
    d["months_since_flight"] = np.where((h > 0).any(1), (h > 0).argmax(1), LOOKBACK)
    for name in ("km", "earned", "redeemed"):
        v = activity[name].to_numpy()
        d[f"{name}_6m"] = np.column_stack([v[r, c - k] for k in range(1, LOOKBACK + 1)]).sum(1)
    return d


BEHAVIOUR = ["flights_6m", "flights_last_month", "active_months", "trend", "months_since_flight",
             "km_6m", "earned_6m", "redeemed_6m"]


def _permutation_p(y, p, observed, n_perm=2000):
    rng = np.random.default_rng(SEED)
    hits = sum(roc_auc_score(rng.permutation(y), p) >= observed for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def run(members, activity):
    tr = add_behaviour(member_months(members, FLIGHTS_START, VALID_END), activity)
    te = add_behaviour(member_months(members, VALID_END + 1, TEST_END), activity)
    for d in (tr, te):
        for col in DEMOGRAPHIC:
            d[col] = pd.Categorical(d[col], categories=sorted(members[col].unique()))
    out = {}
    for name, pick in (("spike_month", lambda d: d[d["tenure"] == SPIKE]), ("other_months", lambda d: d[d["tenure"] != SPIKE])):
        a, b = pick(tr), pick(te)
        dum = lambda d: pd.get_dummies(d[DEMOGRAPHIC], drop_first=True).astype(float)
        models = {
            "behaviour_logistic": (a[BEHAVIOUR], b[BEHAVIOUR], make_pipeline(StandardScaler(), LogisticRegression())),
            "behaviour_lightgbm": (a[BEHAVIOUR], b[BEHAVIOUR], None),
            "demographics_logistic": (dum(a), dum(b), make_pipeline(StandardScaler(), LogisticRegression(C=0.1))),
        }
        res = {"train_months": [label(a["p"].min()), label(a["p"].max())], "train_rows": len(a), "train_cancellations": int(a["y"].sum()),
               "test_rows": len(b), "test_cancellations": int(b["y"].sum()), "models": {}}
        for k, (xa, xb, est) in models.items():
            est = est or LGBMClassifier(n_estimators=60, learning_rate=0.05, num_leaves=7,
                                        min_child_samples=min(100, len(a) // 10), random_state=SEED, verbose=-1)
            p = est.fit(xa, a["y"]).predict_proba(xb)[:, 1]
            auc = float(roc_auc_score(b["y"], p))
            res["models"][k] = {"auc": auc, "auc_ci95": auc_ci(b["y"], p, b["member"]),
                                "permutation_p": _permutation_p(b["y"].to_numpy(), p, auc, 500 if len(b) > 50000 else 2000)}
        g = b.groupby("y")[BEHAVIOUR].mean().round(2)
        res["mean_behaviour_stayed"], res["mean_behaviour_cancelled"] = g.loc[0].to_dict(), g.loc[1].to_dict()
        out[name] = res
    return out
