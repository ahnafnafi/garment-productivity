# Can a model beat a garment factory's own productivity targets?

*Personal portfolio project on a public dataset. Not work for a client or employer.*

**Short answer: no, not overall.** On ten unseen days in March 2015, the best model's average error was 8.6 percentage points. The factory's own targets were off by 8.7. The difference is too small to call a win (95% interval: 0.6 points better to 0.4 points worse).

Two things turned out to matter more than the model:

1. **The productivity records look pinned to the target.** 56% of sewing records land within 0.2 points above target.
2. **Incentives look like a reward for hitting target, not a cause of it.** A model that uses same-day incentive is learning from the answer.

## Results

Average error (MAE) in percentage points. Trained on 1 January to 28 February, tested on 1 to 11 March (212 rows).

| Method | Error in March |
| --- | --- |
| Overall average | 11.5 |
| Team's previous day | 10.3 |
| **Factory's own target** | **8.7** |
| Ridge regression | 8.7 |
| Random forest | 8.6 |
| **Gradient boosting (chosen on cross-validation)** | **8.6** |

![Model comparison](figures/models.png)

The average hides a split. The model beats the target in **finishing** (13.2 vs 14.7) and loses in **sewing** (4.7 vs 3.5), where the records sit almost on the target already.

**As an early warning it helps a little.** A quarter of team-days miss target. Among the 42 team-days the model ranked riskiest, 45% missed. It caught 36% of all misses. That may justify a supervisor's glance, not an automatic decision.

## Why incentive is not in the model

![Records bunch at the target](figures/bunching.png)

![Hit rate by incentive](figures/incentive.png)

Sewing teams that got an incentive had hit target 92% of the time, against 36% for teams that got none. Bigger incentives go with higher hit rates. That is what you would see if the bonus were paid *after* a team succeeds. The dataset does not say when incentives are set, so this is an inference, not a fact.

It also breaks models. In finishing, every incentive in the data falls on one day (9 March), at up to 3,600 BDT. Adding the end-of-day columns (incentive, overtime, idle time, work in progress) takes ridge regression from 8.7 to **25.3** points of error in March. A random forest with the same columns scores 7.8, which looks better but relies on information a supervisor would not have in the morning.

## Would raising incentives raise productivity?

This data cannot answer that.

| Comparison | Productivity change per extra 10 BDT |
| --- | --- |
| Naive, same day | +4.5 points |
| Same day, controlling for team, day, target, style and team size | +3.4 points |
| *Yesterday's* incentive on today's productivity | +0.9 points |

The effect shrinks as the comparison gets fairer, and even the last row can reflect teams on a good run. The honest next step is a trial: see [EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md).

## How it was tested

- **Split by time, not at random**, so the model never sees the future. Cross-validation folds are cut between days.
- **Only morning information** goes into the main model: team, department, day, target, garment complexity (SMV), team size, style changes and the team's *earlier* results.
- **The model was chosen on cross-validation**, not on the March result.
- **Uncertainty:** 90% prediction intervals covered 95% of March results, but they are wide (plus or minus 35 points).

Limits, intended use and retraining rules are in [MODEL_CARD.md](MODEL_CARD.md).

## Run it

```bash
pip install -r requirements.txt
python analysis.py   # all results and charts, about a minute
python power.py      # trial length calculation
```

## Credits

Data: [Productivity Prediction of Garment Employees](https://doi.org/10.24432/C51S6D), UCI Machine Learning Repository, CC BY 4.0. One Bangladeshi factory, 1 January to 11 March 2015.
