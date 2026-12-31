"""How long must an incentive trial run? Prints the smallest effect it could detect."""
import numpy as np
import statsmodels.formula.api as smf
from analysis import load

sew = load().query("department == 'sewing'").copy()
sew["week"] = sew.date.dt.isocalendar().week.astype(int)
w = sew.groupby(["team", "week"], as_index=False).agg(y=("actual_productivity", "mean"), n=("hit", "size"))
w = w[w.n >= 4]
# Team-week noise left after removing stable team differences and factory-wide weeks.
sd = np.sqrt(smf.ols("y ~ C(team) + C(week)", w).fit().scale)
print(f"noise per team-week: {sd * 100:.1f} points ({len(w)} team-weeks)")
for weeks in (4, 8, 12):
    # 2.8 = 80% power at the 5% level; half of the team-weeks are treated.
    print(f"{weeks:>2} weeks x 12 teams: detects {2.8 * 2 * sd / np.sqrt(12 * weeks) * 100:.1f} points or more")
