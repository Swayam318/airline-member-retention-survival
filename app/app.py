"""Retention desk for the loyalty marketing team.
Run from the repo root:  python -m streamlit run app/app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retention.config import SPIKE, label, period
from retention.data import load_activity, load_members
from retention.segments import HOLD_BACK, PLAYBOOK, SEGMENTS, month8_test
from score import contact_list

st.set_page_config(page_title="Retention desk", layout="wide")


@st.cache_data
def tables():
    m = load_members()
    return m, load_activity(m)


@st.cache_data
def month_view(month):
    m, a = tables()
    model, everyone, contacts = contact_list(m, a, month)
    return model.spike, model.other, everyone, contacts


st.title("Retention desk")
options = {label(period(2018, 12) - i): period(2018, 12) - i for i in range(13)}
month = options[st.sidebar.selectbox("Last complete month", list(options))]
spike, other, everyone, contacts = month_view(month)
to_contact = contacts[contacts["group"] == "contact"]

st.subheader(f"This month: contact {len(to_contact)} members")
st.write(f"They reach membership month {SPIKE} in **{label(month + 2)}**, when about **{spike:.0%}** cancel. "
         f"In any other month about {other:.1%} do. Another {len(contacts) - len(to_contact)} similar members are held back "
         "on purpose, so you can measure whether contacting people works.")
a, b, c = st.columns(3)
a.metric("Active members covered", f"{len(everyone):,}")
b.metric("Expected to cancel next month", f"{everyone['risk_next_month'].sum():.0f}")
c.metric("Quiet members (no flights in 6 months)", int((everyone["segment"] == "Quiet").sum()))

st.caption("Not covered: 1,686 members who joined in 2012. Their cancellations appear never to have been recorded, so no risk can be given.")

who, groups, find, cost = st.tabs(["Who to contact", "Member groups", "Find a member", "Is it worth it?"])
NAMES = {"member": "Member", "membership_month": "Months as member", "segment": "Group", "flights_last_6m": "Flights, last 6 months",
         "card": "Card", "promotion_2018": "Joined on 2018 Promotion", "note": "Note", "city": "City", "province": "Province", "risk_next_month": "Cancel risk, next month",
         "risk_next_6_months": "Cancel risk, next 6 months"}
PCT = {v: "{:.1%}" for k, v in NAMES.items() if k.startswith("risk")}

with who:
    st.markdown(f"**What to do:** {PLAYBOOK['Approaching month 8']['what']}.")
    st.markdown(f"**When:** {PLAYBOOK['Approaching month 8']['when']}.")
    show = to_contact[["member", "city", "province", "card", "flights_last_6m", "risk_next_6_months"]].rename(columns=NAMES)
    st.dataframe(show.style.format({**PCT, "Flights, last 6 months": "{:.0f}", "Member": "{:d}"}, na_rep="unclear records"), hide_index=True, use_container_width=True)
    st.download_button("Download contact list", to_contact.to_csv(index=False), f"contact_{label(month)}.csv", "text/csv")
    st.download_button("Download held-back list (do not contact)", contacts[contacts["group"] != "contact"].to_csv(index=False),
                       f"held_back_{label(month)}.csv", "text/csv")

with groups:
    st.info("Members held back for the month-8 test must not get the month-8 offer. Use the list in 'Who to contact', not a whole group.")
    for s in SEGMENTS:
        g = everyone[everyone["segment"] == s]
        with st.container(border=True):
            st.markdown(f"**{s}**: {len(g):,} members, {g['risk_next_6_months'].mean():.1%} expected to cancel within 6 months")
            p = PLAYBOOK[s]
            st.markdown(f"- **Who:** {p['who']}\n- **When:** {p['when']}\n- **What:** {p['what']}\n- **Why:** {p['why']}\n"
                        f"- **Owner:** {p['owner']}\n- **Measure:** {p['measure']}")

with find:
    n = st.text_input("Loyalty number")
    if n:
        hit = everyone[everyone["member"].astype(str) == n.strip()]
        if hit.empty:
            st.warning("No active member with that number this month. They may have cancelled or not joined yet, "
                       "or have joined in 2012 (those records are incomplete).")
        else:
            st.dataframe(hit.rename(columns=NAMES).style.format({**PCT, "Flights, last 6 months": "{:.0f}", "Member": "{:d}"}, na_rep="unclear records"), hide_index=True)
            person = hit.iloc[0]
            test = month8_test(person["member"], person["membership_month"])
            if test == "hold back":
                st.error(f"{HOLD_BACK}.")
            elif test == "contacted" and person["segment"] == "Approaching month 8":
                st.success("Action: already on last month's contact list. Follow up only if the email was not opened.")
            # After month 8 both test groups get the same ordinary action, so the test measures only the month-8 contact.
            if person["segment"] != "Approaching month 8" or test == "contact":
                st.markdown(f"**Action:** {PLAYBOOK[person['segment']]['what']}.")

with cost:
    st.write("The three starting values are examples, not findings. Replace them with your own; the loyalty data does not contain them.")
    x, y, z = st.columns(3)
    price = x.number_input("Cost per contact (CAD)", 0.0, 500.0, 15.0)
    works = y.slider("Share of cancellations that contact prevents (%)", 1, 60, 20)
    worth = z.number_input("Profit from keeping one member (CAD)", 0.0, 10000.0, 800.0)
    saved = len(to_contact) * spike * works / 100
    net = saved * worth - len(to_contact) * price
    p, q, r = st.columns(3)
    p.metric("Members kept", f"{saved:.1f}")
    q.metric("Net result this month (CAD)", f"{net:,.0f}")
    r.metric("Break-even profit per member (CAD)", f"{price / (spike * works / 100):,.0f}")
    st.caption("The share prevented is unknown until the two groups are compared at the end of month 12. Count only members who stay, not those who leave later.")
