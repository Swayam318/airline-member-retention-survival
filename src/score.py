"""Monthly contact list.  python src/score.py --month 2018-12
Writes results/contact_list_<month>.csv and results/model.json (the two rates)."""
import argparse
import json

from retention.config import RESULTS, SPIKE, label, period
from retention.data import load_members, load_activity
from retention.models import TwoRate
from retention.segments import assign, in_holdout, HOLD_BACK, PLAYBOOK


def contact_list(members, activity, month):
    model = TwoRate().fit(members, month)
    d = assign(members, activity, month)
    d["risk_next_month"] = model.risk_next(d["membership_month"], 1).round(4)
    d["risk_next_6_months"] = model.risk_next(d["membership_month"], 6).round(4)
    c = d[d["membership_month"] == SPIKE - 2].copy()            # each member appears on exactly one list
    c["group"] = ["hold back (no contact)" if in_holdout(i) else "contact" for i in c["member"]]
    c["month_8_is"] = label(month + 2)
    c["action"] = [HOLD_BACK if g.startswith("hold") else PLAYBOOK["Approaching month 8"]["what"] for g in c["group"]]
    return model, d, c.sort_values(["group", "member"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="2018-12", help="last complete month, YYYY-MM")
    y, m = map(int, ap.parse_args().month.split("-"))
    members = load_members()
    model, _, c = contact_list(members, load_activity(members), period(y, m))
    c.to_csv(RESULTS / f"contact_list_{y}-{m:02d}.csv", index=False)
    json.dump({"learned_from_12_months_to": f"{y}-{m:02d}", "cancel_rate_month_8": model.spike,
               "cancel_rate_other_months": model.other}, open(RESULTS / "model.json", "w"), indent=2)
    print(f"{len(c)} members have completed month 6; {(c['group'] == 'contact').sum()} to contact, the rest held back")


if __name__ == "__main__":
    main()
