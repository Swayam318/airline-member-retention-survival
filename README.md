# Airline loyalty: who needs attention, and when

A retention tool and analysis for an airline loyalty programme: cancellation risk, customer value, member groups and a monthly contact list.

**Half of all cancellations happen in one month, the 8th after joining.** Flying habits, points and demographics did not show who will cancel. Members who joined on the 2018 Promotion flew about three times as far as others in July-December 2018, yet cancelled in month 8 at a similar rate. So the tool tells marketing *when* to contact members, and holds back half of them to measure whether contact works.

![Retention desk](results/figures/app.png)

Built for the Consulting & Analytics Club (IIT Guwahati) airline loyalty problem. The data describes a fictional airline, so the month-8 pattern may come from how the data was made. The full write-up is in [`reports/report.pdf`](reports/report.pdf).

## What the problem asked for

| Asked | Delivered |
|---|---|
| Predict and define churn, without future information | Churn is formal cancellation. Going quiet is rare (24 to 108 established members in any month) and 67-85% of them fly again within six months |
| Question CLV | Among established members, the highest-CLV quarter flies 15,546 km in the next six months and the lowest 15,145 km, with the same cancellation rate (2.3%). Distance is not profit, so this does not make CLV useless |
| Distinct, actionable segments | Four groups by membership stage, checked at three dates |
| Specific interventions | Who, when, what, why, owner and measure for each group |
| Working prototype | Streamlit retention desk |
| Report for non-technical readers | `reports/report.pdf`, with three recommendations |

## Findings

![Cancellation risk by membership month](results/figures/risk_by_membership_month.png)

- **7.1% of members cancel in month 8, against 0.21% in any other month** (data to 2017). That month holds 723 of 1,422 cancellations.
- **There is no general first-year problem.** Without month 8, risk is 0.21% a month in the first year and 0.22% later.
- **The month-8 rate grew, then levelled off:** 2.3% of 2013 joiners, 10.2% of 2016, 11.7% of 2017 and 11.0% of 2018 joiners seen so far.
- **2018 Promotion joiners fly 2.9 times as far:** 45,004 km against 15,358 km in July-December 2018 (95% range of the ratio 2.8 to 3.0). Members who joined just before or after fly normal amounts.
- **But they do not stay longer:** 10.5% cancelled in month 8, against 12.4% of those who joined in the six months before, a difference within chance. Everyone who joined in those months was on the promotion, so this does not show that it caused the flying.
- **The extra flying started on a date, not at joining.** February and March joiners flew close to normal amounts until April. In May all three joining groups jumped together, which points to something that began then, such as a summer bonus, or to how the data was generated.
- **Among established members, nothing tested predicts future flying.** Across eight signals, including CLV and card tier, the strongest correlation is 0.03.

![Flying by promotion joiners](results/figures/promotion_flying.png)

| Group (June 2018) | Members | Cancelled in next 6 months | Action |
|---|---|---|---|
| Approaching month 8 | 394 | 15.0% | Personal email, follow-up call, one offer |
| New member | 1,672 | 8.8% | Automated welcome and points reminder |
| Quiet | 62 | 0.0% | One check-in email |
| Settled | 9,885 | 1.5% | Seasonal fares only, no retention offer |

## Model

Twelve models were compared. For each year from 2015 to 2018 they learned from earlier years only and predicted that year. The average of 2015-2017 chose the model; 2018 was the test. The main ones:

| Model | Log loss 2015-17 | Log loss 2018 | Month 8, 2018 (325 actual) | Other months, 2018 (320 actual) |
|---|---|---|---|---|
| **Two rates, last 12 months (chosen)** | 22.34 | **22.67** | 300 | 304 |
| Spike logistic | 22.33 | 22.89 | 476 | 306 |
| Small LightGBM | 22.38 | 22.73 | 288 | 347 |
| Kaplan-Meier, last 12 months | 22.60 | 23.00 | 300 | 310 |
| Cox, all history | 23.42 | 23.54 | 309 | 456 |
| Cox, last 12 months | 23.61 | 23.59 | 291 | 335 |
| Constant rate | 27.56 | 28.61 | 12 | 599 |

Log loss is per 1,000 member-months; lower is better. The rule was to take the simplest model within 0.05 of the best. The chosen model and a small LightGBM are roughly tied. Across 30 small LightGBM settings none had a lower 2018 error, but the gaps were tiny (0.00 to 0.18) and 7 were within chance. It predicted 603 cancellations for 2018 and 645 happened.

With membership month held fixed, behaviour models scored AUC 0.47-0.52 and demographics 0.49-0.51 on 2018. None is reliably better than a coin flip. They learned from only six months of data, so a weak pattern could be missed.

## Does it pay?

In 2018 about 233 members a month reached month 8. The data has no costs or profits, so this is the break-even profit per kept member:

| Cost per contact | Contact prevents 10% | 20% | 30% |
|---|---|---|---|
| $5 | $431 | $215 | $144 |
| $15 | $1,292 | $646 | $431 |
| $30 | $2,585 | $1,292 | $862 |

Success is measured as still being a member at the end of month 12, because an offer could simply delay leaving. Detecting a 30% cut in month-8 cancellations needs 1,280 members in each group: about 11 months to enrol and 6 more to measure. That test has only a 45% chance of showing a 20% cut, the case behind the $646 figure; detecting 20% needs 3,018 per group and about 32 months in total.

## Data decisions

| Problem | Action |
|---|---|
| None of 1,686 joiners from 2012 is recorded as cancelling; 12.8% of them never fly in 2017-18, against 0.3% of 2013 joiners | Excluded as missing records; the tool makes no predictions for them |
| 163 members have repeated, often conflicting, activity rows | Left out of flying analyses; flagged in the tool |
| 498 members have flights dated before joining | Set to zero as a safeguard; changes no result |
| 20 negative salaries; salary missing for all "College" members and nobody else | Negatives treated as missing; salary not used to predict cancellation |
| CLV and card tier are undated and may include the future | Not used to predict cancellation; examined separately |

## Limitations

- Whether contact prevents cancellation is unknown. That is why the contact list has a held-back half.
- 2018 was not fully untouched: earlier exploration with another churn definition looked at parts of it, and the two-rate model was added after an early comparison on 2017.
- August 2018 had 78 cancellations against 48 predicted, outside the 95% range and unexplained. The other 11 months were inside.
- Everyone at the same stage gets the same risk.

## Get the data

The data is not stored in this repo. Download it from [Maven Analytics: Airline Loyalty Program](https://mavenanalytics.io/data-playground/airline-loyalty-program) (free account needed; listed there as public domain) and put these two files in `data/raw/`, with these exact names:

| File | Rows |
|---|---|
| `Customer Loyalty History.csv` | 16,737 |
| `Customer Flight Activity.csv` | 392,936 |

If your row counts differ, try the download on Maven's [guided project page](https://mavenanalytics.io/guided-projects/airline-loyalty-program).

## Run it

Python 3.13.

```
pip install -r requirements.txt
python -m streamlit run app/app.py       # the retention desk
python src/train.py                      # full analysis, about 2.5 minutes
python src/report.py                     # rebuild the report
python src/score.py --month 2018-12      # contact list as CSV
python -m pytest -q                      # tests; those needing the data are skipped without it
```

`train.py` checks 12 key conclusions and stops if one no longer holds. Other numbers here are copied from `results/metrics.json`.

**Code:** MIT licence.
