"""Loading, cleaning and integrity checks."""
import numpy as np
import pandas as pd

from .config import RAW, FLIGHTS_START, TEST_END, MIN_COHORT_YEAR, period, label

KEY = ["Loyalty Number", "Year", "Month"]


def _read(name):
    if not (RAW / name).exists():
        raise FileNotFoundError(f"'{name}' is not in data/raw. The data is not stored in this repo; see 'Get the data' in README.md.")
    return pd.read_csv(RAW / name)


def load_members(min_cohort=MIN_COHORT_YEAR):
    m = _read("Customer Loyalty History.csv")
    m["enrol"] = period(m["Enrollment Year"], m["Enrollment Month"])
    m["cancel"] = period(m["Cancellation Year"], m["Cancellation Month"])     # NaN = not cancelled
    m["promo"] = (m["Enrollment Type"] == "2018 Promotion").astype(int)
    m["cohort"] = m["Enrollment Year"]
    return m[m["cohort"] >= min_cohort].reset_index(drop=True)


def _raw_flights():
    f = _read("Customer Flight Activity.csv")
    f["p"] = period(f["Year"], f["Month"])
    return f


def ids_with_repeated_months(f=None):
    """Members with more than one activity row for the same month. Their rows
    often conflict, so which one is right cannot be known."""
    f = _raw_flights() if f is None else f
    return set(f.loc[f.duplicated(KEY, keep=False), "Loyalty Number"])


ACTIVITY = {"flights": "Total Flights", "km": "Distance", "earned": "Points Accumulated", "redeemed": "Points Redeemed"}


def load_activity(members):
    """{measure: members x months table}. Members with repeated months are left
    out. Activity dated before enrolment is set to 0 (this changes no result:
    every feature window starts after enrolment)."""
    f = _raw_flights()
    f = f[~f["Loyalty Number"].isin(ids_with_repeated_months(f))]
    e = members.set_index("Loyalty Number")["enrol"]
    out = {}
    for name, col in ACTIVITY.items():
        w = f.pivot(index="Loyalty Number", columns="p", values=col)
        w = w.loc[w.index.isin(e.index)].reindex(columns=range(FLIGHTS_START, TEST_END + 1)).fillna(0)
        before = np.asarray(w.columns)[None, :] < e.loc[w.index].to_numpy()[:, None]
        out[name] = w.mask(before, 0.0)
    return out


def integrity_report():
    m, f = load_members(min_cohort=0), _raw_flights()
    rep = f[f["Loyalty Number"].isin(ids_with_repeated_months(f))]
    dup = rep[rep.duplicated(KEY, keep=False)]
    conflict = dup.groupby(KEY)["Total Flights"].nunique().gt(1)
    j = f.drop_duplicates(KEY).merge(m[["Loyalty Number", "enrol"]], on="Loyalty Number")
    early = j[(j["p"] < j["enrol"]) & (j["Total Flights"] > 0)]
    flown = f.groupby("Loyalty Number")["Total Flights"].sum()
    m["never_flew"] = m["Loyalty Number"].map(flown).eq(0)
    uncancelled = m[m["cancel"].isna()]
    c12, c13 = m[m["cohort"] == 2012], m[m["cohort"] == 2013]
    return {
        "members": int(len(m)), "cancellations": int(m["cancel"].notna().sum()),
        "joiners_2012": int(len(c12)), "joiners_2012_cancelled": int(c12["cancel"].notna().sum()),
        "joiners_2013": int(len(c13)), "joiners_2013_cancelled": int(c13["cancel"].notna().sum()),
        "uncancelled_with_no_flights_2017_18_by_joining_year": {
            str(k): float(v) for k, v in uncancelled.groupby("cohort")["never_flew"].mean().items()},
        "joiners_2012_with_no_flights_2017_18": int(c12["never_flew"].sum()),
        "earliest_cancellation": label(m["cancel"].min()),
        "members_with_repeated_activity_months": int(rep["Loyalty Number"].nunique()),
        "repeated_member_months": int(len(conflict)), "repeated_member_months_conflicting": int(conflict.sum()),
        "members_with_flights_before_enrolment": int(early["Loyalty Number"].nunique()),
        "flight_rows_before_enrolment": int(len(early)),
        "negative_salaries": int((m["Salary"] < 0).sum()),
        "salary_missing_share_by_education": m.groupby("Education")["Salary"].apply(
            lambda s: round(float(s.isna().mean()), 3)).to_dict(),
    }
