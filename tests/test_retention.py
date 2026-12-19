"""Run from the repo root:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retention.behaviour import add_behaviour
from retention.config import RAW, SPIKE, FLIGHTS_START, TEST_END, period
from retention.models import Cox, TwoRate
from retention.panel import member_months, durations
from retention.segments import assign, in_holdout, month8_test, HOLD_BACK, PLAYBOOK, SEGMENTS
from retention.data import load_activity, load_members
from score import contact_list

T = period(2018, 1)
needs_data = pytest.mark.skipif(not (RAW / "Customer Flight Activity.csv").exists(), reason="raw data not downloaded")


def people(rows):
    d = pd.DataFrame(rows, columns=["Loyalty Number", "enrol", "cancel"])
    for c in ("Gender", "Education", "Marital Status", "Province", "City", "Loyalty Card"):
        d[c] = "x"
    return d.assign(promo=0, cancel=d["cancel"].astype(float))


def flights(ids, value=1.0):
    t = pd.DataFrame(value, index=pd.Index(ids), columns=range(FLIGHTS_START, TEST_END + 1))
    return {k: t.copy() for k in ("flights", "km", "earned", "redeemed")}


def test_period_handles_year_end():
    assert period(2018, 1) - period(2017, 12) == 1


def test_member_months_stop_at_cancellation():
    d = member_months(people([(1, T, T + 2), (2, T, None)]), 0, T + 4)
    a, b = d[d.member == 1], d[d.member == 2]
    assert a.y.tolist() == [0, 0, 1] and a.tenure.tolist() == [0, 1, 2]
    assert b.y.sum() == 0 and len(b) == 5


def test_member_months_respects_window_and_past_cancellations():
    d = member_months(people([(1, T - 10, T - 5), (2, T - 10, T + 9), (3, T + 9, None)]), T, T + 1)
    assert d.member.tolist() == [2, 2] and d.y.sum() == 0 and d.tenure.tolist() == [10, 11]


def test_durations_hide_later_cancellations():
    d = durations(people([(1, T, T + 3), (2, T, T + 9)]), T + 5).set_index("Loyalty Number")
    assert d.loc[1, ["duration", "event"]].tolist() == [3, 1]
    assert d.loc[2, ["duration", "event"]].tolist() == [5, 0]


def test_behaviour_uses_only_earlier_months():
    m = people([(1, FLIGHTS_START, None)])
    act = flights([1])
    d = member_months(m, 0, FLIGHTS_START + 8)
    before = add_behaviour(d, act)
    row = before[before.p == FLIGHTS_START + 8]
    for k in act:
        act[k].loc[1, list(range(FLIGHTS_START + 8, TEST_END + 1))] = 99
    after = add_behaviour(d, act)
    pd.testing.assert_frame_equal(row, after[after.p == FLIGHTS_START + 8])


def test_two_rate_risk():
    m = TwoRate()
    m.spike, m.other = 0.10, 0.01
    r = m.risk_next([SPIKE - 1, SPIKE, SPIKE - 3], 1)
    assert r == pytest.approx([0.10, 0.01, 0.01])
    assert m.risk_next([SPIKE - 1], 2)[0] == pytest.approx(1 - 0.9 * 0.99)


def test_segments_and_future_flights():
    m = people([(1, T - 2, None), (2, T - 6, None), (3, T - 7, None), (4, T - 8, None), (5, T - 9, None), (6, T - 9, T)])
    act = flights([1, 2, 3, 4, 5, 6])
    act["flights"].loc[5, list(range(T - 5, T + 1))] = 0            # flies again later: must still be Quiet now
    s = assign(m, act, T).set_index("member").segment
    assert s.to_dict() == {1: "New member", 2: "Approaching month 8", 3: "Approaching month 8", 4: "Settled", 5: "Quiet"}


def test_unclear_flying_records_are_flagged():
    m = people([(1, T - 9, None), (2, T - 9, None)])
    s = assign(m, flights([1]), T).set_index("member")
    assert s.loc[1, "note"] == "" and "conflict" in s.loc[2, "note"]


@needs_data
def test_held_back_members_are_never_given_the_offer():
    m = load_members()
    _, _, c = contact_list(m, load_activity(m), TEST_END)
    held = c[c["group"] != "contact"]
    assert len(held) and (held["action"] == HOLD_BACK).all() and not (c.loc[c["group"] == "contact", "action"] == HOLD_BACK).any()
    i = int(held["member"].iloc[0])
    assert [month8_test(i, t) for t in (5, 6, 7, 12, 13)] == [None, "hold back", "hold back", "hold back", None]


@needs_data
@pytest.mark.parametrize("window", [None, 12])
def test_cox_reproduces_its_own_training_total(window):
    m, end = load_members(), period(2017, 12)
    d = member_months(m, 0 if window is None else end - window + 1, end)
    p, s = Cox(window).fit(m, end).predict(d), d["tenure"] == SPIKE
    assert p[s].sum() == pytest.approx(d.loc[s, "y"].sum(), rel=0.08)


@needs_data
def test_app_runs_and_finds_members():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "app.py"), default_timeout=120).run()
    assert not app.exception
    app.selectbox[0].select("2017-12").run()
    member = str(app.dataframe[0].value.iloc[0, 0])
    app.text_input[0].set_value(member).run()
    assert not app.exception and not app.warning
    everyone = assign(load_members(), load_activity(load_members()), period(2017, 12))
    held = next(i for i, t in zip(everyone.member, everyone.membership_month) if month8_test(i, t) == "hold back")
    app.text_input[0].set_value(str(held)).run()
    assert "DO NOT CONTACT" in app.error[0].value
    waiting = next(i for i, t in zip(everyone.member, everyone.membership_month) if t == 6 and month8_test(i, t) == "hold back")
    app.text_input[0].set_value(str(waiting)).run()
    assert "DO NOT CONTACT" in app.error[0].value and not any("**Action:**" in x.value for x in app.markdown)
    app.text_input[0].set_value("1").run()
    assert app.warning


@needs_data
def test_both_test_groups_get_the_same_action_after_month_8():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "app.py"), default_timeout=120).run()
    m = load_members()
    e = assign(m, load_activity(m), TEST_END)
    e = e[e["membership_month"].between(SPIKE, 12)]
    e["group"] = [month8_test(i, t) for i, t in zip(e["member"], e["membership_month"])]
    checked = set()
    for (segment, group), g in e.groupby(["segment", "group"]):
        app.text_input[0].set_value(str(g["member"].iloc[0])).run()
        assert any(PLAYBOOK[segment]["what"] in x.value for x in app.markdown)
        assert bool(app.error) == (group == "hold back")
        checked.add((segment, group))
    assert checked == {(s, g) for s in ("Quiet", "Settled") for g in ("contacted", "hold back")}


def test_playbook_covers_every_segment():
    assert set(PLAYBOOK) == set(SEGMENTS)


def test_holdout_is_stable_and_about_half():
    a = [in_holdout(i) for i in range(4000)]
    assert a == [in_holdout(i) for i in range(4000)] and 0.46 < np.mean(a) < 0.54
