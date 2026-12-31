"""Can a model beat a garment factory's own productivity targets?

Run:  python analysis.py
Prints every number used in the README and saves the charts to figures/.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error as mae, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
TEST_START = "2015-03-01"
TARGET = "actual_productivity"
R = {}  # every reported number is stored here and written to results.json


# ---------- 1. Load and clean ----------
def load(path="data/garments_worker_productivity.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    # The raw file spells sewing "sweing" and has "finishing" with a trailing space.
    df["department"] = df["department"].str.strip().replace("sweing", "sewing")
    df = df.sort_values(["date", "department", "team"]).reset_index(drop=True)
    df["gap"] = df[TARGET] - df["targeted_productivity"]
    df["hit"] = (df["gap"] >= 0).astype(int)
    # History features. shift(1) means each row only sees that team's EARLIER days.
    # A team can have two rows on one day, so average per day before shifting.
    keys = ["department", "team"]
    daily = df.groupby(keys + ["date"], as_index=False)[[TARGET, "gap"]].mean()
    g = daily.groupby(keys)
    daily["prev_productivity"] = g[TARGET].shift(1)
    daily["prev5_productivity"] = g[TARGET].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    daily["prev5_gap"] = g["gap"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    hist = ["prev_productivity", "prev5_productivity", "prev5_gap"]
    return df.merge(daily[keys + ["date"] + hist], on=keys + ["date"], how="left")


CAT = ["department", "team", "day"]
# Known at the START of the shift, so a supervisor could really use them.
MORNING = ["targeted_productivity", "smv", "no_of_workers", "no_of_style_change",
           "prev_productivity", "prev5_productivity", "prev5_gap"]
# Only known (or only settled) once the day is over.
AFTER = ["incentive", "over_time", "idle_time", "idle_men", "wip"]


# ---------- 2. Models ----------
def pipe(model, num):
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ])
    return make_pipeline(prep, model)


def day_splits(dates, n=5):
    """Forward-chaining folds cut between DAYS, so one day is never in both sides."""
    days = np.sort(dates.unique())
    blocks = np.array_split(days, n + 1)
    for i in range(1, n + 1):
        past = np.concatenate(blocks[:i])
        yield np.where(dates.isin(past))[0], np.where(dates.isin(blocks[i]))[0]


def fit_models(train, num):
    X, y, cv = train[CAT + num], train[TARGET], list(day_splits(train["date"]))
    grid = {
        "Ridge regression": (Ridge(), {"ridge__alpha": [1, 10, 100]}),
        "Random forest": (RandomForestRegressor(300, random_state=SEED, n_jobs=-1),
                          {"randomforestregressor__min_samples_leaf": [3, 10, 20]}),
        "Gradient boosting": (HistGradientBoostingRegressor(loss="absolute_error", random_state=SEED),
                              {"histgradientboostingregressor__learning_rate": [0.03, 0.1],
                               "histgradientboostingregressor__max_leaf_nodes": [7, 15]}),
    }
    return {k: GridSearchCV(pipe(m, num), g, cv=cv, scoring="neg_mean_absolute_error").fit(X, y)
            for k, (m, g) in grid.items()}


def bootstrap_by_day(dates, diff, n=5000):
    """95% interval for a mean difference, resampling whole days."""
    rng = np.random.default_rng(SEED)
    d = pd.DataFrame({"date": dates.values, "x": np.asarray(diff)}).groupby("date")["x"].agg(["sum", "count"]).values
    i = rng.integers(0, len(d), (n, len(d)))
    return np.percentile(d[i, 0].sum(1) / d[i, 1].sum(1), [2.5, 97.5])


def main():
    df = load()
    train, test = df[df.date < TEST_START], df[df.date >= TEST_START]
    R["rows"] = {"all": len(df), "train": len(train), "test": len(test),
                 "test_days": int(test.date.nunique()), "last_day": str(df.date.max().date())}

    # ---------- 3. Baselines, then models ----------
    fallback = train[TARGET].mean()
    base = {
        "Overall average": np.full(len(test), fallback),
        "Team's previous day": test["prev_productivity"].fillna(fallback),
        "Factory's own target": test["targeted_productivity"],
    }
    rows = [{"model": k, "cv": np.nan, "test": mae(test[TARGET], v)} for k, v in base.items()]
    folds = list(day_splits(train["date"]))
    rows[2]["cv"] = np.mean([mae(train[TARGET].iloc[v], train.targeted_productivity.iloc[v]) for _, v in folds])
    fitted = {}
    for label, num in {"morning": MORNING, "leaky": MORNING + AFTER}.items():
        fitted[label] = fit_models(train, num)
        for name, m in fitted[label].items():
            rows.append({"model": f"{name} ({label})", "cv": -m.best_score_,
                         "test": mae(test[TARGET], m.predict(test[CAT + num]))})
    table = pd.DataFrame(rows).round(4)
    print(table.to_string(index=False))
    R["models"] = table.replace({np.nan: None}).to_dict("records")

    # The model is chosen on cross-validation, never on the March result.
    best = max(fitted["morning"], key=lambda k: fitted["morning"][k].best_score_)
    model = fitted["morning"][best]
    pred = model.predict(test[CAT + MORNING])
    diff = (test[TARGET] - pred).abs() - test["gap"].abs()
    lo, hi = bootstrap_by_day(test["date"], diff)
    R["chosen"] = {"name": best, "params": {k.split("__")[1]: v for k, v in model.best_params_.items()},
                   "mae_minus_target_mae": diff.mean(), "ci95": [lo, hi]}

    # ---------- 4. Is "actual productivity" pinned to the target? ----------
    sew = df[df.department == "sewing"]
    near = lambda s: float(((s.gap >= 0) & (s.gap < 0.002)).mean())
    R["bunching"] = {"sewing": near(sew), "finishing": near(df[df.department == "finishing"])}
    R["incentive"] = {
        "hit_rate_paid": sew[sew.incentive > 0].hit.mean(), "n_paid": int((sew.incentive > 0).sum()),
        "hit_rate_unpaid": sew[sew.incentive == 0].hit.mean(), "n_unpaid": int((sew.incentive == 0).sum()),
        "spearman_with_same_day_productivity": sew[["incentive", TARGET]].corr("spearman").iloc[0, 1],
        "finishing_days_with_incentive": int(df[(df.department == "finishing") & (df.incentive > 0)].date.nunique()),
    }

    # ---------- 5. Causal question: naive vs adjusted ----------
    s = sew.assign(inc10=sew.incentive / 10, day_id=sew.date.astype(str))
    f = {"naive": f"{TARGET} ~ inc10",
         "controls": f"{TARGET} ~ inc10 + targeted_productivity + smv + no_of_workers + no_of_style_change + C(team) + C(day_id)"}
    R["effect_per_10_BDT"] = {}
    for k, eq in f.items():
        r = smf.ols(eq, s).fit(cov_type="cluster", cov_kwds={"groups": s.team})
        R["effect_per_10_BDT"][k] = {"coef": r.params["inc10"], "ci95": r.conf_int().loc["inc10"].tolist()}
    # Timing test: does YESTERDAY's incentive predict TODAY's productivity?
    s = s.sort_values("date")
    s["inc10_prev"] = s.groupby("team")["inc10"].shift(1)
    r = smf.ols(f"{TARGET} ~ inc10_prev + prev_productivity + targeted_productivity + smv + no_of_workers + C(team) + C(day_id)",
                s.dropna(subset=["inc10_prev", "prev_productivity"])).fit()
    R["effect_per_10_BDT"]["yesterdays_incentive"] = {"coef": r.params["inc10_prev"], "ci95": r.conf_int().loc["inc10_prev"].tolist()}

    # ---------- 6. Trust checks ----------
    # Split-conformal 90% interval: calibrate on the last 20% of training days.
    days = np.sort(train.date.unique()); cut = days[int(len(days) * 0.8)]
    fit, cal = train[train.date < cut], train[train.date >= cut]
    m = model.best_estimator_.fit(fit[CAT + MORNING], fit[TARGET])
    err = (cal[TARGET] - m.predict(cal[CAT + MORNING])).abs()
    q = np.quantile(err, min(1, np.ceil(0.9 * (len(err) + 1)) / len(err)))
    inside = (test[TARGET] - m.predict(test[CAT + MORNING])).abs() <= q
    R["interval90"] = {"half_width": q, "coverage_march": inside.mean(),
                       **{f"coverage_{d}": inside[test.department == d].mean() for d in ("sewing", "finishing")}}
    e = test.assign(model=(test[TARGET] - pred).abs(), target=test.gap.abs())
    R["mae_by_department"] = e.groupby("department")[["model", "target"]].mean().to_dict("index")
    R["mae_by_team"] = e.groupby("team")[["model", "target"]].mean().to_dict("index")
    # As an early-warning tool: rank rows by predicted shortfall.
    short = test.targeted_productivity - pred
    k = int(round(len(test) * 0.2)); top = short.nlargest(k).index
    R["early_warning"] = {"auc_miss": roc_auc_score(1 - test.hit, short), "base_miss_rate": 1 - test.hit.mean(),
                          "flagged": k, "miss_rate_in_flagged": 1 - test.hit[top].mean(),
                          "share_of_misses_caught": (1 - test.hit[top]).sum() / (1 - test.hit).sum()}

    # ---------- 7. Charts ----------
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    blue, grey = "#2563a8", "#9aa3ad"
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.hist(sew.gap * 100, bins=np.arange(-50, 45, 1), color=blue)
    ax.set(xlabel="Actual minus target productivity (percentage points)", ylabel="Sewing team-days",
           title=f"{R['bunching']['sewing']:.0%} of sewing records land within 0.2 points above target")
    fig.tight_layout(); fig.savefig("figures/bunching.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    b = pd.cut(sew.incentive, [-1, 0, 30, 45, 60, 80, 200], labels=["None", "1-30", "31-45", "46-60", "61-80", "81+"])
    h = sew.groupby(b, observed=True).hit.mean() * 100
    ax.bar(h.index, h, color=[grey] + [blue] * 5)
    for i, v in enumerate(h): ax.text(i, v + 1.5, f"{v:.0f}%", ha="center")
    ax.set(ylim=(0, 110), xlabel="Incentive that day (BDT)", ylabel="Team-days that hit target (%)",
           title="Incentives follow success: paid teams had nearly always hit target")
    fig.tight_layout(); fig.savefig("figures/incentive.png"); plt.close(fig)

    t = table[~table.model.str.contains("leaky")].sort_values("test", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.barh(t.model.str.replace(" (morning)", "", regex=False), t.test * 100,
            color=[grey if m in base else blue for m in t.model])
    for i, v in enumerate(t.test * 100): ax.text(v + 0.1, i, f"{v:.1f}", va="center")
    ax.set(xlabel="Average error on unseen March days (percentage points)", title="Lower is better. Grey = no machine learning")
    fig.tight_layout(); fig.savefig("figures/models.png"); plt.close(fig)

    clean = lambda o: round(float(o), 4) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else str(o)
    walk = lambda o: {str(k): walk(v) for k, v in o.items()} if isinstance(o, dict) else [walk(v) for v in o] if isinstance(o, (list, tuple)) else (o if o is None or isinstance(o, (int, str)) else clean(o))
    json.dump(walk(R), open("results.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in walk(R).items() if k != "models"}, indent=1))


if __name__ == "__main__":
    main()
