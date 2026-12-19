"""Build reports/report.pdf. Numbers come from results/metrics.json; train.py
stops if one of the key conclusions worded here is no longer true.
Run after train.py:  python src/report.py"""
import json

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether

from retention.config import RESULTS, FIGURES, REPORTS
from retention.segments import PLAYBOOK, SEGMENTS

H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=18, leading=23, spaceAfter=8)
H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13, leading=17, spaceBefore=10, spaceAfter=5, keepWithNext=1)
B = ParagraphStyle("b", fontName="Helvetica", fontSize=10.5, leading=15.5, spaceAfter=6)
CELL = ParagraphStyle("c", fontName="Helvetica", fontSize=8.8, leading=11.5)
HEAD = ParagraphStyle("ch", parent=CELL, fontName="Helvetica-Bold")


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def table(rows, widths, split=False):
    data = [[Paragraph(str(c), HEAD if i == 0 else CELL) for c in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5")), ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t if split else KeepTogether(t)


def img(name, w):
    iw, ih = ImageReader(str(FIGURES / name)).getSize()
    return Image(str(FIGURES / name), width=w * mm, height=w * mm * ih / iw)


def bullets(items):
    return [Paragraph("&bull; " + x, B) for x in items]


def main():
    m = json.load(open(RESULTS / "metrics.json"))
    di, r, mo, v, b = m["data_integrity"], m["risk"], m["models"], m["value"], m["business"]
    t, yr = mo["test"], m["joining_years"]["spike_rate"]
    ch, promo = mo["chosen"], m["joining_years"]["promotion_2018"]
    f, gr, aug = t["scores"][ch], r["growth_by_joining_year"], t["monthly"]["2018-08"]
    inside = sum(x["range95"][0] <= x["actual"] <= x["range95"][1] for x in t["monthly"].values())
    seg = m["segments"]
    last = seg["2018-06"]
    be, ex = b["break_even_profit_per_kept_member"], b["experiment"]["30%"]
    quiet = list(m["quiet_by_month"].values())
    again = [q["flew_again_rate"] for q in quiet if "flew_again_rate" in q]
    pf, small = v["promotion_2018"], mo["small_lightgbm_settings"]
    pm = {k: x["promotion"] / x["others"] for k, x in pf["monthly_km"].items()}
    may, may_o = pf["monthly_km"]["2018-05"]["by_joining_month"], pf["monthly_km"]["2018-05"]["others"]
    on, off = pf["jul_dec_2018_km"]["promotion"], pf["jul_dec_2018_km"]["others"]
    cors = [abs(x) for c in v["correlation_with_next_6m_km"].values() for x in c]
    clv = v["by_clv_quarter"]
    P = lambda x: Paragraph(x, B)

    s = [Paragraph("Keeping airline loyalty members: when to act, on whom, and at what cost", H1),
         Paragraph("Summary", H2),
         P(f"Half of all cancellations happen in one month, the 8th after joining ({pct(r['share_in_spike_month'])} of {r['cancellations']:,} "
           f"to the end of 2017). In that month {pct(r['spike_month']['rate'])} of members cancel. In any other month "
           f"{pct(r['all_other_months']['rate'], 2)} do. Flying habits, points and demographics did not show who will cancel. "
           f"Members who joined on the 2018 Promotion flew about {pf['ratio']:.0f} times as far as others in July-December 2018, yet cancelled in month 8 at a similar rate.")]
    s += bullets([f"<b>Who needs attention:</b> members about to reach month 8, around {b['contacts_per_month']:.0f} a month in 2018.",
                  "<b>What to do:</b> contact them once, about a month ahead, with a personal email, a follow-up call and one offer.",
                  f"<b>What it must earn:</b> if a contact costs $15 and prevents 1 in 5 of these cancellations, each member kept must be worth "
                  f"${be['15']['20%']:,.0f} in profit to break even.",
                  "<b>What we do not know:</b> whether contact prevents cancellation. The tool therefore holds back half the list, "
                  "so the airline can measure it."])
    s += [P("This is a widely shared practice dataset about a fictional airline. The exact month-8 pattern may come from how the data was made, so "
            "treat the numbers as a demonstration of the method."),
          Paragraph("1. The question, and what we mean by churn", H2),
          P("The airline wants to know who is likely to leave, who is valuable, and what to do about it. We looked at three ways a member could be "
            "said to leave:")]
    s += [table([["Definition", "What the data shows", "Decision"],
                 ["Formal cancellation", f"{di['cancellations']:,} members, each with a month", "Used as churn. It is final, dated and unambiguous."],
                 ["No flights for six months", f"Between {min(q['members'] for q in quiet)} and {max(q['members'] for q in quiet)} established members in any month, and "
                  f"{min(again):.0%}-{max(again):.0%} flew again in the next six months",
                  "Not churn. Handled as a separate 'Quiet' group."],
                 ["No points redeemed", f"Redeeming is rare: members who never cancelled redeemed nothing in {v['share_of_months_with_no_redemption_members_who_stayed']:.0%} of their months", "Not churn. It would label normal members as lost."]],
                [38, 78, 58]), Spacer(1, 6),
          P("Each member is followed month by month from joining until they cancel or the data ends. That lets us use members who have not cancelled yet, "
            "and lets risk change with length of membership. Every prediction uses only information from earlier months."),
          Paragraph("2. Cleaning decisions", H2),
          P("The data has several errors. Each decision below was made so that it cannot leak future information into the model or quietly change the result.")]
    u = di["uncancelled_with_no_flights_2017_18_by_joining_year"]
    s += [table([["Problem found", "What we did, and why"],
                 [f"None of the {di['joiners_2012']:,} members who joined in 2012 is recorded as cancelling ({di['joiners_2013_cancelled']} of "
                  f"{di['joiners_2013']:,} from 2013 did)",
                  f"Excluded. {pct(u['2012'])} of them have no flights at all in 2017-2018, against {pct(u['2013'])} of uncancelled 2013 joiners, so "
                  "their cancellations were probably never recorded. The tool makes no predictions for them."],
                 [f"{di['members_with_repeated_activity_months']} members have several activity rows for the same month, and "
                  f"{di['repeated_member_months_conflicting']:,} of {di['repeated_member_months']:,} such months disagree on flights",
                  "Left out of every analysis of flying. Kept in the cancellation analysis, which does not use flights."],
                 [f"{di['members_with_flights_before_enrolment']} members have flights dated before they joined",
                  "Set to zero as a safeguard. It changes no result, because every flying measure starts after joining."],
                 [f"{di['negative_salaries']} negative salaries; salary missing for every member with 'College' education and for nobody else",
                  "Negative values treated as missing. Salary is not used to predict cancellation, because 'missing' would simply mean 'College'."],
                 ["Lifetime value (CLV) covers 'all flights ever booked'; card tier has no date",
                  "Both may include the future, so neither is used to predict cancellation. Section 5 examines them separately."]], [78, 96], split=True),
          Paragraph("3. When members cancel", H2), img("risk_by_membership_month.png", 150),
          P(f"The risk is flat apart from month 8. It is the same in the rest of the first year ({pct(r['first_year_excluding_spike']['rate'], 2)} a month) "
            f"as later ({pct(r['after_first_year']['rate'], 2)}). So a general 'first-year problem' does not exist, although an ordinary summary "
            "report would suggest one."),
          P(f"The month-8 rate rose from {pct(yr['2013']['rate'])} of 2013 joiners to {pct(yr['2016']['rate'])} of 2016 joiners. Since then it has been "
            f"roughly level: {pct(yr['2017']['rate'])} for 2017 and {pct(yr['2018']['rate'])} for the 2018 joiners seen so far. The risk in "
            f"other months did not change detectably between joining years (p = {gr['other_months']['chi_square_p']:.2f})."),
          img("retention_by_joining_year.png", 112),
          Paragraph("4. The model", H2),
          P("We compared twelve models, from a single constant rate to LightGBM. For each year from 2015 to 2018, every model learned from earlier years only "
            "and predicted that year. The average of 2015-2017 chose the model; 2018 was the test. Where it made sense, models were also given the two "
            "advantages the simple model has: learning only from the latest 12 months, and knowing that month 8 is special. Month 8 already stood out in the "
            "data up to 2014.")]
    rows = [["Model", "Average error 2015-17", "Error 2018", "2018 gap to chosen (95% range)", "Month 8: predicted (actual)", "Other months: predicted (actual)"]]
    for k, x in sorted(t["scores"].items(), key=lambda kv: mo["selection_mean"][kv[0]]):
        ci = t["gap_to_chosen_ci95"].get(k)
        rows.append([f"<b>{k}</b>" if k == ch else k, f"{mo['selection_mean'][k]:.2f}", f"{x['log_loss_x1000']:.2f}", f"{ci[0]:+.2f} to {ci[1]:+.2f}" if ci else "chosen",
                     f"{x['spike_predicted']:.0f} ({x['spike_actual']})", f"{x['other_predicted']:.0f} ({x['other_actual']})"])
    sl, sm = "Spike logistic (all history + month 8)", "Small LightGBM (recent + month 8)"
    s += [table(rows, [58, 22, 18, 30, 23, 23]), Spacer(1, 6),
          P("Error is log loss per 1,000 member-months; lower is better."),
          P(f"<b>The simplest useful model was as good as any.</b> It is two numbers from the latest 12 months: {pct(t['rates_used']['month_8'])} in month 8 and "
            f"{pct(t['rates_used']['other'], 2)} in any other month. In 2015-2017 the spike logistic model ({mo['selection_mean'][sl]:.2f}) and the small "
            f"LightGBM ({mo['selection_mean'][sm]:.2f}) were practically tied with it ({mo['selection_mean'][ch]:.2f}), so we took the simplest. "
            f"In 2018 it and the small LightGBM were again roughly tied: across {small['settings_tried']} small LightGBM settings, none had a lower error, but the gaps were tiny "
            f"({small['gap_2018_min']:.2f} to {small['gap_2018_max']:.2f}) and {small['ci_includes_zero']} were within chance."),
          P(f"For 2018 it predicted {f['cancellations_predicted']:.0f} cancellations and {f['cancellations_actual']} happened. {inside} of 12 months fell inside the "
            f"95% range. August did not ({aug['actual']} against {aug['predicted']:.0f} predicted), and we have no explanation for it."),
          img("predicted_vs_actual_2018.png", 165), Paragraph("Do flying habits show who will cancel?", H2)]
    sp, ot = m["behaviour"]["spike_month"], m["behaviour"]["other_months"]
    rows = [["Compared members", "Information used", "2018 score (AUC)", "95% range"]]
    names = {"behaviour_logistic": "Flights, distance, points (logistic)", "behaviour_lightgbm": "Flights, distance, points (LightGBM)", "demographics_logistic": "Demographics (logistic)"}
    for g, n in ((sp, "Both in month 8"), (ot, "Both in other months")):
        rows += [[n, names[k], f"{x['auc']:.2f}", f"{x['auc_ci95'][0]:.2f} to {x['auc_ci95'][1]:.2f}"] for k, x in g["models"].items()]
    s += [P("We compared members at the same stage, using six months of flights, distance and points earned and redeemed. A score of 0.50 is a coin flip."),
          table(rows, [45, 65, 32, 32]), Spacer(1, 6),
          P(f"None is reliably better than a coin flip. Scores slightly below 0.50 in month 8 are within chance, not a reverse signal. The finding is limited: "
            f"these models learned from six months of data with {sp['train_cancellations']} month-8 cancellations, so a weak pattern could be missed, "
            "and the data has nothing on complaints, service problems or app use."),
          Paragraph("5. Does CLV tell the full story?", H2),
          P(f"Not on its own. CLV is total invoice value to date. We asked whether it says who will fly more next. We took {v['members_at_last_month']:,} members in mid-2018 who had at least six months of history and "
            f"measured how far they flew in the next six months. The quarter with the highest CLV averaged {clv['highest']:,.0f} km; the quarter with the lowest averaged "
            f"{clv['lowest']:,.0f} km. Cancellation was also the same: {pct(v['cancel_rate_by_clv_quarter']['highest'])} and {pct(v['cancel_rate_by_clv_quarter']['lowest'])}."),
          img("value_signals.png", 115),
          P(f"For these established members, the other signals did no better. Across eight signals and three dates, the strongest correlation with future distance was {max(cors):.2f}, where 1 would be perfect. "
            f"A LightGBM model given all eight signals together, so that it could find combinations such as salary with card tier, did no better than guessing "
            "the average."),
          P("<b>Distance is not profit.</b> The data has no fares or margins by month, so this shows that CLV does not predict activity. It does not show that CLV is useless for judging profit."),
          Paragraph("The exception: members who joined on the 2018 Promotion", H2),
          P(f"The {on['members']} promotion joiners who stayed averaged {on['mean']:,.0f} km in July-December 2018, against {off['mean']:,.0f} km for everyone else: {pf['ratio']:.1f} times as much "
            f"(95% range {pf['ratio_ci95'][0]:.1f} to {pf['ratio_ci95'][1]:.1f}). Being new does not explain it. Members who joined just before or after flew "
            f"{pf['jul_dec_2018_km']['joined_nov17_to_jan18_or_may18']['mean']:,.0f} km, and those who joined in the same months of 2017 flew {pf['feb_apr_2017_joiners_jul_dec_2017_km']['mean']:,.0f} km in that "
            "July-December."), img("promotion_flying.png", 125),
          P("<b>The extra flying began on a date, not at joining.</b> February and March joiners flew close to normal amounts until April. In May all three joining groups jumped together, to "
            f"{min(may.values()) / may_o:.1f}-{max(may.values()) / may_o:.1f} times the distance of other members. The gap narrowed to {pm['2018-11']:.1f} times in November and widened to {pm['2018-12']:.1f} times in December. "
            "That points to something that started in May, such as a summer bonus for these members, or to how the data was generated. It fits less well with the promotion simply attracting frequent flyers. "
            f"Flying more did not mean staying: {pct(promo['promotion']['rate'])} of promotion joiners cancelled in month 8, against {pct(promo['standard_joined_six_months_before']['rate'])} of those who joined "
            "in the six months before, a difference within chance. Everyone who joined in February-April 2018 was on the promotion, so we cannot say it <i>caused</i> the extra flying."),
          P("Two more things a summary report would hide:")]
    km = v["average_km_by_calendar_month"]
    s += bullets(["<b>Among established members, a list built on CLV or card tier does not pick those who will fly more.</b>",
                  f"<b>Season matters for everyone at once.</b> Average distance is {km['7'] / km['1']:.1f} times higher in July than in January. A member who looks less "
                  "active in winter is usually just following the season."])
    s += [P("Looking ahead, attention should go first to members the airline is most likely to lose soon."),
          Paragraph("6. Four member groups", H2),
          P("We grouped members by stage of membership, because stage is what separates their risk of leaving. Groups built on CLV or demographics would look different on "
            "paper but leave at the same rate. The order below held at all three dates we checked. Promotion joiners are not a separate group, because they differ in flying and not in risk."),
          ]
    rows = [["Group", "Members, June 2018", "Cancelled in next 6 months", "Flew in next 6 months"]]
    rows += [[k, f"{last[k]['members']:,}", pct(last[k]["cancel_rate"]), pct(last[k]["flew_again_rate"], 0)] for k in SEGMENTS]
    s += [table(rows, [50, 40, 45, 39]), Spacer(1, 4), img("segment_outcomes.png", 105),
          P("'New members' look risky only because many of them reach month 8 within the six months. 'Quiet' is a small group; none cancelled in these "
            "periods, so a light message is enough."),
          Paragraph("7. What to do for each group", H2),
          P("Each row can be handed to an operations team as it stands. The actions are proposals based on timing; the data does not show how members respond to any offer.")]
    s += [table([["Group", "Who", "When", "What", "Why", "Owner and measure"]] +
                [[k, *(PLAYBOOK[k][x] for x in ("who", "when", "what", "why")), f"{PLAYBOOK[k]['owner']}. {PLAYBOOK[k]['measure']}"] for k in SEGMENTS],
                [22, 29, 27, 40, 32, 26], split=True), Spacer(1, 6),
          Paragraph("8. Does it pay?", H2),
          P(f"In 2018, {b['contacts']:,} members reached month 8 and {b['cancellations_in_month_8']} cancelled then. The loyalty data has no contact costs or profit "
            "figures, so the table shows the profit one kept member must bring for the programme to break even.")]
    s += [table([["Cost per contact", "Contact prevents 10%", "Prevents 20%", "Prevents 30%"]] +
                [[f"${c}"] + [f"${be[c][k]:,.0f}" for k in ("10%", "20%", "30%")] for c in be], [42, 44, 44, 44]), Spacer(1, 6),
          P("CLV should not be used here as the value of a kept member: it is total invoice value, not profit. Finance should supply the profit figure."),
          Paragraph("9. Three recommendations", H2)]
    s += [P(f"<b>1. Find out what happens at month 8.</b> A jump this exact suggests a programme rule, such as a joining benefit ending. Ask Programme Operations to list "
            "every rule, email and charge that applies in months 7 to 9. <i>CFO:</i> costs almost nothing and may remove the cause. <i>CMO:</i> fixes the experience for every new member."),
          P(f"<b>2. Run the month-8 contact as a fair test.</b> Contact half the members entering month 7 and hold back the other half. Compare how many are still members at the end of "
            f"month 12, not month 8, because the offer could simply delay leaving. Detecting a 30% cut in month-8 cancellations needs {ex['members_per_group']:,} members in each group "
            f"(5% significance, 80% power): about {ex['months_to_enrol']:.0f} months to enrol and 6 more to measure. "
            f"<b>That test could easily miss a smaller effect:</b> if contact prevents only 20%, it has a {b['chance_30%_test_detects_20%_cut']:.0%} chance of showing it. Detecting 20% needs "
            f"{b['experiment']['20%']['members_per_group']:,} per group and about {b['experiment']['20%']['months_to_result']:.0f} months in total. So decide first which effect is worth paying for: at $15 a contact, break-even is "
            f"${be['15']['30%']:,.0f} per kept member at 30% and ${be['15']['20%']:,.0f} at 20%. <i>CFO:</i> no full rollout until it beats the break-even table. "
            "<i>CMO:</i> a clear answer on whether this message works."),
          P("<b>3. Repeat the 2018 Promotion with a comparison group, and do not rank members by CLV or card tier alone.</b> First ask what started in May 2018. Then offer the promotion to a random half of new joiners and compare flying and profit. "
            "<i>CFO:</i> shows whether the extra flying pays for the promotion, whose cost is not in this data. <i>CMO:</i> tests the strongest link to flying we found."),
          Paragraph("10. The tool", H2), img("app.png", 92),
          P("The retention desk opens on one sentence: how many members to contact this month. Below it are the contact list to download, what to do for each group, a "
            "lookup for any member, and a calculator where the manager enters their own costs."),
          Paragraph("11. Limits of this work", H2)]
    s += bullets(["The data is fictional, so the month-8 pattern should be checked on real records before money is spent.",
                  "2018 was not a fully untouched test. Earlier exploration, with a different definition of churn, looked at parts of it, and the two-rate model was added after an early "
                  "comparison on 2017.",
                  "Everyone at the same stage gets the same risk. The model says when to act, not which individual will leave.",
                  f"The tool leaves out the {di['joiners_2012']:,} members who joined in 2012, and flags the {di['members_with_repeated_activity_months']} whose flying records conflict, because it cannot tell whether they are quiet.",
                  "Break-even figures assume that a prevented cancellation is not just a delayed one."])
    REPORTS.mkdir(exist_ok=True)

    def number(c, doc):
        c.setFont("Helvetica", 8)
        c.drawCentredString(A4[0] / 2, 8 * mm, str(doc.page))
    SimpleDocTemplate(str(REPORTS / "report.pdf"), pagesize=A4, leftMargin=17 * mm, rightMargin=17 * mm, topMargin=15 * mm, bottomMargin=15 * mm,
                      title="Keeping airline loyalty members").build(s, onFirstPage=number, onLaterPages=number)
    print("saved reports/report.pdf")


if __name__ == "__main__":
    main()
