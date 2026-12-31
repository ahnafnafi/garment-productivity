# Would higher incentives raise productivity? A trial the factory could run

**Question.** If a sewing team is *offered* a higher incentive before the shift, does it produce more?

**Why a trial.** In past data, incentives follow success, so comparing paid with unpaid teams overstates the effect.

**Design.** 12 sewing teams, 12 weeks. Pair the weeks. In the first week of each pair, draw 6 teams at random to be offered the higher rate; in the second week the other 6 get it. Announce it on the first morning of the week. Every team is offered the higher rate for 6 of the 12 weeks, which is fairer and removes stable differences between teams.

**Primary measure.** Pieces passed by quality control per worker-hour. *Not* the recorded productivity score, because that score bunches at the target.

**Watch for harm.** Defect rate, overtime hours, absences and injuries.

**Length.** Run `power.py`. Team results are noisy (12.6 points per team-week), so length matters:

| Length | Smallest effect it could detect |
| --- | --- |
| 4 weeks | about 10 points |
| 8 weeks | about 7 points |
| 12 weeks | about 6 points |

These use the recorded score as a stand-in for noise. Redo the calculation once pieces-per-hour data exists.

**Analysis, fixed in advance.** Compare offered with not-offered team-weeks, adjusting for team and week. Report the estimate and its 95% interval.

**If there is no effect.** Report it the same way: "we can rule out gains larger than X", and compare X with what the incentive costs.

**Main risks.** Teams on the current rate may feel unfairly treated, workers may move between teams, and extra effort in one week may carry into the next. Agree the rotation with workers first.
