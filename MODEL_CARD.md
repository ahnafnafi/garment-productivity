# Model card

**What it does.** Predicts a team's productivity for the day from information available at the start of the shift.

**Model.** Gradient boosting (scikit-learn), trained to minimise absolute error, chosen by forward-chaining cross-validation.

**Training data.** 985 team-days from one Bangladeshi garment factory, 1 January to 28 February 2015.

**Test data.** 212 team-days, 1 to 11 March 2015.

| Measure | Model | Factory's target |
| --- | --- | --- |
| Average error, all | 8.6 points | 8.7 points |
| Average error, sewing | 4.7 | 3.5 |
| Average error, finishing | 13.2 | 14.7 |

**Uneven performance.** Error by team runs from about 4 points (team 12) to 15 points (team 7). Each team has only about 18 test rows, so treat team figures as rough.

**Reasonable use.** Helping a supervisor choose which teams to check first.

**Do not use it to** set pay, judge workers, replace targets, or decide incentives.

**Known limits**

- One factory, about ten weeks, data from 2015.
- Recorded productivity bunches at the target, so the outcome itself may not be a clean measurement.
- Ten test days is a small test.
- It shows patterns, not causes.

**When to retrain.** Monthly, and whenever its error over two weeks is worse than the factory target's error, or a new style, team or incentive rule comes in.
