"""Full analysis. Run from the repo root:  python src/train.py
Writes results/metrics.json and the figures, then checks that the key conclusions
worded in the README and report still hold."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
from scipy.stats import chi2_contingency, norm

from retention import behaviour, segments, value
from retention.config import RESULTS, FIGURES, VALID_END, TEST_END, SPIKE, DEMOGRAPHIC, label, period
from retention.data import load_members, load_activity, integrity_report
from retention.evaluate import score, member_bootstrap, two_rate_range
from retention.models import CANDIDATES, SMALL_SETTINGS, Cox, SmallBoosted, TwoRate
from retention.panel import member_months, durations

RED, BLUE = "#C0392B", "#B8C7D6"
SELECTION_YEARS, TEST_YEAR = (2015, 2016, 2017), 2018
CHOSEN_IF_TIED = "Two rates (recent + month 8)"     # simplest model that knows about month 8
TIE = 0.05                                           # log loss per 1,000 member-months


def wilson(k, n, z=1.96):
    p = k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def rate(d):
    k, n = int(d["y"].sum()), len(d)
    return {"cancelled": k, "members": n, "rate": k / n, "ci95": wilson(k, n)}


def with_cohort(d, members):
    return d.assign(cohort=d["member"].map(members.set_index("Loyalty Number")["cohort"]))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)


def risk_by_month(members):
    """When members cancel, on data to the end of 2017."""
    past = with_cohort(member_months(members, 0, VALID_END), members)
    g = past.groupby("tenure")["y"].agg(["sum", "count"])
    spike, rest = past[past["tenure"] == SPIKE], past[past["tenure"] != SPIKE]
    fig, ax = plt.subplots(figsize=(9, 4))
    h = 100 * (g["sum"] / g["count"])[:37]
    ax.bar(h.index, h, color=[RED if t == SPIKE else "#7F9DB9" for t in h.index])
    ax.set(xlabel="Months since joining", ylabel="Members cancelling that month (%)",
           title="Cancellation risk is flat except for one month (joined 2013-2017, data to Dec 2017)")
    save(fig, "risk_by_membership_month.png")
    growth = {}
    for name, d in (("spike_month", spike), ("other_months", rest)):
        t = d.groupby("cohort")["y"].agg(["sum", "count"])
        growth[name] = {"rates": {str(c): float(v) for c, v in (t["sum"] / t["count"]).items()},
                        "chi_square_p": float(chi2_contingency(np.array([t["sum"], t["count"] - t["sum"]])).pvalue)}
    return {"cancellations": int(g["sum"].sum()), "in_spike_month": int(g.loc[SPIKE, "sum"]),
            "share_in_spike_month": float(g.loc[SPIKE, "sum"] / g["sum"].sum()), "spike_month": rate(spike), "all_other_months": rate(rest),
            "first_year_excluding_spike": rate(rest[rest["tenure"] <= 12]), "after_first_year": rate(rest[rest["tenure"] > 12]),
            "growth_by_joining_year": growth}


def joining_years(members):
    """Descriptive, all years."""
    full, d = member_months(members, 0, TEST_END), durations(members, TEST_END)
    sp = with_cohort(full[full["tenure"] == SPIKE], members)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for y, part in d.groupby("cohort"):
        KaplanMeierFitter().fit(part["duration"], part["event"], label=str(y)).plot_survival_function(ax=ax, ci_show=False)
    ax.set(xlim=(0, 24), ylim=(0.75, 1.005), xlabel="Months since joining", ylabel="Share still a member",
           title="Retention by joining year: the month-8 drop grew until about 2016")
    save(fig, "retention_by_joining_year.png")
    # Every Feb-Apr 2018 joiner was on the promotion, so the six months of
    # standard joiners just before are the closest available comparison.
    months = sorted(members.loc[members["promo"] == 1, "enrol"].unique())
    start = int(min(months))
    return {"spike_rate": {str(k): rate(v) for k, v in sp.groupby("cohort")},
            "promotion_2018": {"joining_months": [label(e) for e in months], "promotion": rate(sp[sp["promo"] == 1]),
                               "standard_joined_six_months_before": rate(sp[(sp["promo"] == 0) & sp["enrol"].between(start - 6, start - 1)])}}


def cox_and_demographics(members):
    d = durations(members, VALID_END)
    cox = Cox().fit(members, VALID_END)
    x = cox._x(d).assign(duration=d["duration"].to_numpy() + 1, event=d["event"].to_numpy())
    p = proportional_hazard_test(cox.model, x, time_transform="rank").summary["p"]
    return {"joining_year_proportional_hazards_p": float(p["enrol_years"]),
            "logrank_p": {c: float(multivariate_logrank_test(d["duration"], d[c], d["event"]).p_value) for c in DEMOGRAPHIC}}


def compare_models(members):
    """Every year from 2015: learn from all earlier years, predict that year.
    2015-2017 choose the model; 2018 is the test."""
    out = {"log_loss": {k: {} for k in CANDIDATES}}
    for year in (*SELECTION_YEARS, TEST_YEAR):
        end = period(year - 1, 12)
        d = member_months(members, end + 1, end + 12)
        preds = {k: make().fit(members, end).predict(d) for k, make in CANDIDATES.items()}
        for k, p in preds.items():
            out["log_loss"][k][str(year)] = score(d, p)["log_loss_x1000"]
    out["small_lightgbm_settings"] = small_lightgbm(members, out["log_loss"][CHOSEN_IF_TIED])
    mean = {k: float(np.mean([v[str(y)] for y in SELECTION_YEARS])) for k, v in out["log_loss"].items()}
    best = min(mean, key=mean.get)
    chosen = CHOSEN_IF_TIED if mean[CHOSEN_IF_TIED] <= mean[best] + TIE else best
    # preds and d now belong to the test year
    scores = {k: score(d, p) for k, p in preds.items()}
    out.update(selection_mean=mean, best_on_selection_years=best, chosen=chosen,
               rule=f"simplest model within {TIE} of the best average log loss on 2015-2017",
               test={"member_months": len(d), "scores": scores, "gap_to_chosen_ci95": member_bootstrap(d, preds, chosen)})
    s = d["tenure"] == SPIKE
    two = TwoRate().fit(members, period(TEST_YEAR - 1, 12))
    out["test"]["rates_used"] = {"month_8": two.spike, "other": two.other}
    out["test"]["monthly"] = {}
    for p, g in d.assign(pred=preds[chosen]).groupby("p"):
        k = int((g["tenure"] == SPIKE).sum())
        out["test"]["monthly"][label(p)] = {"actual": int(g["y"].sum()), "predicted": float(g["pred"].sum()),
                                            "range95": two_rate_range(two, k, len(g) - k)}
    order = sorted(CANDIDATES, key=lambda k: -scores[k]["log_loss_x1000"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, kind, title in ((axes[0], "spike", f"Membership month {SPIKE}"), (axes[1], "other", "All other months")):
        ax.barh(order, [scores[k][f"{kind}_predicted"] for k in order], color=[RED if k == chosen else BLUE for k in order])
        actual = scores[chosen][f"{kind}_actual"]
        ax.axvline(actual, color="black", ls="--", lw=1)
        ax.set(title=f"{title}: {actual} actual (dashed)", xlabel="Predicted cancellations, 2018")
    save(fig, "predicted_vs_actual_2018.png")
    out["test"]["spike_month"], out["test"]["other_months"] = rate(d[s]), rate(d[~s])
    return out


def small_lightgbm(members, two_rate_loss):
    """How much does the comparison with a small LightGBM depend on its settings?"""
    loss = {s: [] for s in SMALL_SETTINGS}
    for year in (*SELECTION_YEARS, TEST_YEAR):
        end = period(year - 1, 12)
        d = member_months(members, end + 1, end + 12)
        preds = {s: SmallBoosted(*s).fit(members, end).predict(d) for s in SMALL_SETTINGS}
        for s, p in preds.items():
            loss[s].append(score(d, p)["log_loss_x1000"])
    preds["two"] = TwoRate().fit(members, end).predict(d)
    ci = member_bootstrap(d, preds, "two")
    gap = [loss[s][-1] - two_rate_loss[str(TEST_YEAR)] for s in SMALL_SETTINGS]
    best = min(SMALL_SETTINGS, key=lambda s: np.mean(loss[s][:-1]))
    return {"settings_tried": len(SMALL_SETTINGS), "best_on_2015_2017": list(best), "gap_2018_min": min(gap), "gap_2018_max": max(gap),
            "ci_includes_zero": sum(ci[s][0] <= 0 <= ci[s][1] for s in SMALL_SETTINGS),
            "better_than_chosen_2018": sum(g < 0 for g in gap)}


def segment_outcomes(members, activity):
    months = [period(2017, 6), period(2017, 12), period(2018, 6)]
    res = {label(t): segments.outcomes(segments.assign(members, activity, t), members, activity, t) for t in months}
    quiet = {}
    for t in range(period(2017, 6), TEST_END + 1):
        g = segments.assign(members, activity, t)
        quiet[label(t)] = {"members": int((g["segment"] == "Quiet").sum())}
        if t + 6 <= TEST_END:
            quiet[label(t)]["flew_again_rate"] = segments.outcomes(g, members, activity, t)["Quiet"]["flew_again_rate"]
    names = segments.SEGMENTS
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (m, r) in enumerate(res.items()):
        ax.bar(np.arange(len(names)) + 0.27 * (i - 1), [100 * r[n]["cancel_rate"] for n in names], 0.25, label=f"from {m}", color=[BLUE, "#7F9DB9", "#3E5F7F"][i])
    ax.set_xticks(range(len(names)), names)
    ax.set(ylabel="Cancelled in next 6 months (%)", title="The groups stay different whenever they are measured")
    ax.legend(fontsize=8)
    save(fig, "segment_outcomes.png")
    return res, quiet


def value_chart(v):
    c = {k: x[-1] for k, x in v["correlation_with_next_6m_km"].items()}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(list(c)[::-1], list(c.values())[::-1], color=BLUE)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlim=(-1, 1), xlabel="Correlation with distance flown in the next 6 months (1 = perfect)", title="Established members: none of these predicts how much they will fly")
    save(fig, "value_signals.png")
    p = v["promotion_2018"]["monthly_km"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    months = list(p)
    for e, c in zip(("2018-02", "2018-03", "2018-04"), ("#7B241C", RED, "#E59866")):
        ax.plot(months, [p[t]["by_joining_month"].get(e, np.nan) for t in months], marker="o", ms=4, color=c, label=f"Promotion, joined {e}")
    ax.plot(months, [p[t]["others"] for t in months], marker="o", ms=4, color="#3E5F7F", label="All other members")
    ax.set(ylabel="Average km per member", ylim=(0, None), title="Promotion joiners flew normal amounts until April, then jumped together in May")
    ax.legend(fontsize=8)
    save(fig, "promotion_flying.png")


def business(test):
    """Contact numbers, break-even and experiment size, all from 2018."""
    n, k = test["spike_month"]["members"], test["spike_month"]["cancelled"]
    base, total = k / n, k + test["other_months"]["cancelled"]

    other = test["other_months"]["rate"]

    def lost_by_month_12(month8_rate):                          # months 7-12: one spike month, five ordinary ones
        return 1 - (1 - month8_rate) * (1 - other) ** 5

    def per_arm(cut):
        """Outcome is leaving by month 12, so a cancellation that is only delayed does not count as prevented."""
        p, q = lost_by_month_12(base), lost_by_month_12(base * (1 - cut))
        return int(np.ceil((norm.ppf(0.975) + norm.ppf(0.8)) ** 2 * (p * (1 - p) + q * (1 - q)) / (p - q) ** 2))

    def power(cut, size):
        p, q = lost_by_month_12(base), lost_by_month_12(base * (1 - cut))
        return float(norm.cdf((p - q) / np.sqrt((p * (1 - p) + q * (1 - q)) / size) - norm.ppf(0.975)))
    return {"contacts": n, "contacts_per_month": n / 12, "cancellations_in_month_8": k, "share_of_all_cancellations": k / total,
            "contacts_per_member_kept": {f"{int(100 * s)}%": 1 / (base * s) for s in (0.1, 0.2, 0.3)},
            "break_even_profit_per_kept_member": {str(c): {f"{int(100 * s)}%": c / (base * s) for s in (0.1, 0.2, 0.3)} for c in (5, 15, 30)},
            "left_by_month_12": lost_by_month_12(base),
            "chance_30%_test_detects_20%_cut": power(0.2, per_arm(0.3)),
            "experiment": {f"{int(100 * c)}%": {"members_per_group": per_arm(c), "months_to_enrol": 2 * per_arm(c) / (n / 12), "months_to_result": 2 * per_arm(c) / (n / 12) + 6} for c in (0.2, 0.3, 0.4)}}


def check_conclusions(r):
    """Key conclusions worded in the README and report. Stop if one stops being true."""
    t, risk, v = r["models"]["test"], r["risk"], r["value"]
    promo, mk = r["joining_years"]["promotion_2018"], v["promotion_2018"]["monthly_km"]
    claims = {
        "about half of cancellations fall in month 8": 0.45 < risk["share_in_spike_month"] < 0.55,
        "background risk does not change by joining year": risk["growth_by_joining_year"]["other_months"]["chi_square_p"] > 0.05,
        "two-rate model chosen": r["models"]["chosen"] == CHOSEN_IF_TIED,
        "no model is significantly better on 2018": all(hi > 0 for _, hi in t["gap_to_chosen_ci95"].values()),
        "no behaviour or demographic model is significantly better than chance": all(
            m["auc_ci95"][0] < 0.5 for g in r["behaviour"].values() for m in g["models"].values()),
        "no demographic log-rank test is significant": min(r["cox"]["logrank_p"].values()) > 0.05,
        "eight signals do not predict future flying of established members": max(abs(x) for c in v["correlation_with_next_6m_km"].values() for x in c) < 0.05
                                          and v["all_signals_model"]["r2"] < 0.01,
        "promotion joiners fly well over twice as much": v["promotion_2018"]["ratio_ci95"][0] > 2.5,
        "promotion joiners flew near-normal amounts until April 2018, then jumped in May": all(
            x < 1.2 * mk[t]["others"] for t in ("2018-03", "2018-04") for x in mk[t]["by_joining_month"].values())
            and all(x > 3 * mk["2018-05"]["others"] for x in mk["2018-05"]["by_joining_month"].values()),
        "promotion month-8 rate is not clearly different": promo["promotion"]["ci95"][1] > promo["standard_joined_six_months_before"]["ci95"][0],
        "no small LightGBM setting beats the chosen model on 2018": r["models"]["small_lightgbm_settings"]["better_than_chosen_2018"] == 0,
        "approaching members cancel most in every snapshot": all(
            max(s, key=lambda k: s[k]["cancel_rate"]) == "Approaching month 8" for s in r["segments"].values()),
    }
    broken = [k for k, ok in claims.items() if not ok]
    if broken:
        raise SystemExit(f"Written conclusions no longer hold, update README and report: {broken}")
    return list(claims)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    members = load_members()
    activity = load_activity(members)
    r = {"data_integrity": integrity_report(), "members_analysed": len(members), "risk": risk_by_month(members),
         "joining_years": joining_years(members), "cox": cox_and_demographics(members), "models": compare_models(members),
         "behaviour": behaviour.run(members, activity), "value": value.run(members, activity)}
    r["segments"], r["quiet_by_month"] = segment_outcomes(members, activity)
    value_chart(r["value"])
    r["business"] = business(r["models"]["test"])
    r["conclusions_checked"] = check_conclusions(r)
    with open(RESULTS / "metrics.json", "w") as f:
        json.dump(r, f, indent=2, default=float)
    print("chosen:", r["models"]["chosen"], "| conclusions checked:", len(r["conclusions_checked"]))


if __name__ == "__main__":
    main()
