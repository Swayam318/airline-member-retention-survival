"""Member-month panel: one row per member per calendar month at risk."""
import numpy as np
import pandas as pd

from .config import DEMOGRAPHIC


def member_months(members, start, end):
    """Rows for every month in [start, end] in which a member is enrolled and
    has not yet cancelled. tenure = months since enrolment, y = cancels in that
    month. Everything except y is known before the month begins."""
    first = np.maximum(members["enrol"].to_numpy(), start)
    last = np.minimum(members["cancel"].fillna(end).to_numpy(), end).astype(int)
    n = np.clip(last - first + 1, 0, None)
    i = np.repeat(np.arange(len(members)), n)
    offset = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    p = first[i] + offset
    d = members.iloc[i]
    out = pd.DataFrame({"member": d["Loyalty Number"].to_numpy(), "p": p, "enrol": d["enrol"].to_numpy(),
                        "tenure": p - d["enrol"].to_numpy(), "promo": d["promo"].to_numpy(),
                        "y": (d["cancel"].to_numpy() == p).astype(int)})
    for c in DEMOGRAPHIC:
        out[c] = d[c].to_numpy()
    return out


def durations(members, end):
    """(duration, event) per member, censored at `end`."""
    m = members[members["enrol"] <= end].copy()
    m["event"] = (m["cancel"] <= end).astype(int)
    m["duration"] = np.where(m["event"] == 1, m["cancel"], end) - m["enrol"]
    return m
