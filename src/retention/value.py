"""Does CLV, or anything else known today, say who will fly more tomorrow?

Future activity is measured as kilometres flown (not profit, which is not in the data) in the next six months by members
who stay enrolled. Forward risk is cancellation in the same period.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from .config import LOOKBACK, SPIKE, SEED, label, period

TIER = {"Star": 1, "Nova": 2, "Aurora": 3}
EDU = {"High School or Below": 1, "College": 2, "Bachelor": 3, "Master": 4, "Doctor": 5}
SIGNALS = {"past_km": "Distance flown, last 6 months", "past_flights": "Flights, last 6 months",
           "past_redeemed": "Points redeemed, last 6 months", "CLV": "CLV recorded by the airline", "tier": "Card tier",
           "Salary": "Salary", "education": "Education level", "tenure": "Length of membership"}


def snapshot(members, activity, month, horizon=6):
    a = members[(members["enrol"] <= month - LOOKBACK + 1) & ~(members["cancel"] <= month)]
    a = a[a["Loyalty Number"].isin(activity["km"].index)].copy()
    ids, past, nxt = a["Loyalty Number"], list(range(month - LOOKBACK + 1, month + 1)), list(range(month + 1, month + horizon + 1))
    for new, old in (("past_km", "km"), ("past_flights", "flights"), ("past_redeemed", "redeemed")):
        a[new] = activity[old].loc[ids, past].sum(axis=1).to_numpy()
    a["next_km"] = activity["km"].loc[ids, nxt].sum(axis=1).to_numpy()
    a["cancels"] = a["cancel"].between(month + 1, month + horizon)
    a["tenure"] = month - a["enrol"]
    a["tier"], a["education"] = a["Loyalty Card"].map(TIER), a["Education"].map(EDU)
    a["Salary"] = a["Salary"].where(a["Salary"] > 0)            # 20 negative salaries are errors
    return a


def promotion(members, activity):
    """Members who joined on the 2018 Promotion (every Feb-Apr 2018 joiner)
    against everyone else, and against Feb-Apr joiners of 2017. Not in the
    snapshots above, which need six months of history."""
    km = activity["km"]
    a = members.set_index("Loyalty Number").loc[km.index]

    def second_half(year, group):
        end = period(year, 12)
        g = a[group & (a["enrol"] <= period(year, 6)) & ~(a["cancel"] <= end)]
        return km.loc[g.index, list(range(period(year, 7), end + 1))].sum(axis=1).to_numpy()
    on = a["promo"].eq(1)
    p, o = second_half(2018, on), second_half(2018, ~on)
    near = second_half(2018, ~on & a["enrol"].between(period(2017, 11), period(2018, 5)))
    last_year = second_half(2017, a["enrol"].between(period(2017, 2), period(2017, 4)))
    rng = np.random.default_rng(SEED)
    ratio = [rng.choice(p, len(p)).mean() / rng.choice(o, len(o)).mean() for _ in range(2000)]
    monthly = {}
    for t in range(period(2018, 3), period(2018, 12) + 1):      # full months of membership only
        here = (a["enrol"] < t) & ~(a["cancel"] <= t)
        monthly[label(t)] = {"promotion": float(km.loc[here & on, t].mean()), "others": float(km.loc[here & ~on, t].mean()),
                             "by_joining_month": {label(e): float(km.loc[here & a["enrol"].eq(e), t].mean())
                                                  for e in sorted(a.loc[on, "enrol"].unique()) if e < t}}
    stay = a[on & ~(a["cancel"] <= period(2018, 12))]
    return {"jul_dec_2018_km": {"promotion": {"members": len(p), "mean": float(p.mean()), "median": float(np.median(p))},
                                "others": {"members": len(o), "mean": float(o.mean()), "median": float(np.median(o))},
                                "joined_nov17_to_jan18_or_may18": {"members": len(near), "mean": float(near.mean())}},
            "feb_apr_2017_joiners_jul_dec_2017_km": {"members": len(last_year), "mean": float(last_year.mean())},
            "ratio": float(p.mean() / o.mean()), "ratio_ci95": [float(v) for v in np.percentile(ratio, [2.5, 97.5])],
            "monthly_km": monthly, "clv_correlation_within_promotion": float(spearmanr(stay["CLV"], p)[0])}


def run(members, activity):
    months = [period(2017, 6), period(2017, 12), period(2018, 6)]
    snaps = {t: snapshot(members, activity, t) for t in months}
    out = {"months": [label(t) for t in months], "correlation_with_next_6m_km": {}}
    for s, name in SIGNALS.items():
        out["correlation_with_next_6m_km"][name] = []
        for t in months:
            d = snaps[t]
            d = d[~d["cancels"] & d[s].notna()]
            out["correlation_with_next_6m_km"][name].append(round(float(spearmanr(d[s], d["next_km"])[0]), 3))
    d = snaps[months[-1]]
    stay = d[~d["cancels"]]
    out["members_at_last_month"] = len(stay)
    for key, col in (("by_clv_quarter", "CLV"), ("by_past_km_quarter", "past_km")):
        q = pd.qcut(stay[col], 4, labels=["lowest", "2nd", "3rd", "highest"])
        out[key] = {str(k): float(v) for k, v in stay.groupby(q, observed=True)["next_km"].mean().items()}
    q = pd.qcut(d["CLV"], 4, labels=["lowest", "2nd", "3rd", "highest"])
    out["cancel_rate_by_clv_quarter"] = {str(k): float(v) for k, v in d.groupby(q, observed=True)["cancels"].mean().items()}

    # All signals together, interactions included: trained on 2017 snapshots, tested on mid-2018.
    cols = [c for c in SIGNALS if c not in ("CLV", "tier")] + ["CLV", "tier"]
    tr = pd.concat([snaps[t] for t in months[:2]])
    tr = tr[~tr["cancels"]]
    m = LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=200, random_state=SEED, verbose=-1)
    pred = m.fit(tr[cols], tr["next_km"]).predict(stay[cols])
    out["all_signals_model"] = {"rank_correlation": float(spearmanr(pred, stay["next_km"])[0]),
                                "r2": float(r2_score(stay["next_km"], pred))}
    out["promotion_2018"] = promotion(members, activity)
    a = members.set_index("Loyalty Number").loc[activity["km"].index]
    stayed = a.index[a["cancel"].isna()]
    redeemed = activity["redeemed"].loc[stayed]
    enrolled = np.asarray(redeemed.columns)[None, :] >= a.loc[stayed, "enrol"].to_numpy()[:, None]
    out["share_of_months_with_no_redemption_members_who_stayed"] = float((redeemed.to_numpy() == 0)[enrolled].mean())
    km = activity["km"].loc[a["promo"] == 0]                    # the promotion would exaggerate summer
    by_month = {p: km.loc[members.set_index("Loyalty Number").loc[km.index, "enrol"] <= p, p].mean() for p in km.columns}
    season = pd.Series({p % 12 + 1: 0.0 for p in km.columns})
    for p, v in by_month.items():
        season[p % 12 + 1] += v / 2
    out["average_km_by_calendar_month"] = {str(k): float(v) for k, v in season.sort_index().items()}
    return out
