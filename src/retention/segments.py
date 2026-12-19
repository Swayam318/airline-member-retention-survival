"""Member segments and the specific action for each.

Segments follow membership stage, because stage is the only thing in this data
that separates future behaviour (value.py shows that past flying, CLV, tier and
demographics do not).
"""
import hashlib

import numpy as np
import pandas as pd

from .config import SPIKE, LOOKBACK, FLIGHTS_START, TEST_END

SEGMENTS = ["Approaching month 8", "New member", "Quiet", "Settled"]

PLAYBOOK = {
    "Approaching month 8": {
        "who": f"Each member once, when they complete membership month {SPIKE - 2}",
        "when": "First working week of membership month 7, about a month before month 8",
        "what": "One personal email plus a follow-up call if unopened after 7 days: what they have earned so far, "
                "what they get by staying, and one offer valid through month 9 (for example, double points on the next booking)",
        "why": "About 1 in 9 cancels in month 8, roughly 50 times the rate of any other month",
        "owner": "Loyalty team", "measure": "Share still members at the end of month 12, contacted vs held-back half"},
    "New member": {
        "who": f"Members in their first {SPIKE - 2} months",
        "when": "Automated, at joining and at month 3",
        "what": "Welcome email explaining how to earn and redeem, then one reminder of the points balance",
        "why": "Risk is low now, but every new member reaches month 8, so the case for staying should be made early",
        "owner": "CRM / email", "measure": "Share who redeem once before month 8"},
    "Quiet": {
        "who": f"Members past month {SPIKE} with no flights in the last {LOOKBACK} months",
        "when": "Once, when they first become quiet",
        "what": "One check-in email asking whether travel plans changed, with route deals for the next peak season",
        "why": "Few members, and most fly again without any contact, so a cheap message is enough",
        "owner": "CRM / email", "measure": "Share flying again within 6 months"},
    "Settled": {
        "who": f"Members past month {SPIKE} who have flown in the last {LOOKBACK} months",
        "when": "Seasonal campaigns only, sent in April and October",
        "what": "Normal newsletter and seasonal fares; no retention offer",
        "why": "About 1 in 500 cancels each month, so a retention offer would mostly go to people who are staying anyway",
        "owner": "Marketing", "measure": "Bookings per campaign"},
}


def in_holdout(number):
    """Stable, random-like 50/50 split, so a member keeps the same group."""
    return int(hashlib.sha256(f"month8-test-{number}".encode()).hexdigest(), 16) % 2 == 0


HOLD_BACK = "DO NOT CONTACT about month 8 (email, call or offer): comparison group until the end of month 12. Send all other emails as normal"


def month8_test(number, tenure):
    """Where a member stands in the month-8 test: None, 'contact', 'contacted'
    or 'hold back'. Held-back members stay protected until month 12, when the
    result is measured."""
    if not SPIKE - 2 <= tenure <= 12:
        return None
    if in_holdout(number):
        return "hold back"
    return "contact" if tenure == SPIKE - 2 else "contacted"


def assign(members, activity, month):
    """One row per member enrolled at the end of `month`, using only activity
    up to that month."""
    if month - LOOKBACK + 1 < FLIGHTS_START or month > TEST_END:
        raise ValueError("flight activity does not cover the six months up to this month")
    a = members[(members["enrol"] <= month) & ~(members["cancel"] <= month)]
    tenure = (month - a["enrol"]).to_numpy()
    window = list(range(month - LOOKBACK + 1, month + 1))
    flown = activity["flights"][window].sum(axis=1)
    flights = a["Loyalty Number"].map(flown)                    # NaN = conflicting activity records
    seg = np.select([tenure < SPIKE - 2, tenure < SPIKE, flights.eq(0).to_numpy()], ["New member", "Approaching month 8", "Quiet"], "Settled")
    return pd.DataFrame({"member": a["Loyalty Number"].to_numpy(), "membership_month": tenure, "segment": seg,
                         "flights_last_6m": flights.to_numpy(), "card": a["Loyalty Card"].to_numpy(),
                         "promotion_2018": a["promo"].eq(1).to_numpy(),
                         "note": np.where(flights.isna(), "Flying records conflict; group uses membership month only", ""),
                         "province": a["Province"].to_numpy(), "city": a["City"].to_numpy()})


def outcomes(seg, members, activity, month, horizon=6):
    """What each segment did in the following months."""
    m = members.set_index("Loyalty Number")
    nxt = activity["flights"][list(range(month + 1, month + horizon + 1))].sum(axis=1)
    d = seg.assign(cancelled=seg["member"].map(m["cancel"]).between(month + 1, month + horizon),
                   flew=seg["member"].map(nxt).gt(0).where(seg["member"].isin(nxt.index)))
    out = {}
    for s, g in d.groupby("segment"):
        out[s] = {"members": len(g), "cancelled": int(g["cancelled"].sum()), "cancel_rate": float(g["cancelled"].mean()),
                  "flew_again_rate": float(g["flew"].dropna().astype(float).mean())}
    return out
