"""
Step 5: Learn what makes a match stick, then re-optimize on it.

  5a  Fit a discrete-time survival model (person-period logistic regression)
      on match_weeks: weekly dropout hazard as a function of pair features,
      with a piecewise baseline by program phase. Standard errors are
      clustered by mentor, since mentors appear in many matches.
  5b  Check recovery: do the estimates match the hidden TRUE_EFFECTS?
      (Only possible with synthetic data. With real data you skip this.)
  5c  Out-of-sample test: train on cohorts 1-3, predict cohort 4.
      Compare the model against the heuristic score on discrimination (AUC)
      and calibration (predicted vs observed retention by risk band).
  5d  Refit on all cohorts, predict 26-week retention for every eligible
      pair, and re-run the step 3 ILP on that prediction.

Run:  python models/survival.py   (after generate.py, score.py, pairs.py)
"""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "models"))
from generate import DB_PATH, PROGRAM_WEEKS, TRUE_EFFECTS  # noqa: E402
from pairs import check_rules, load_candidates, solve_ilp  # noqa: E402
from score import heuristic_score  # noqa: E402

FEATURES = ["goal_jaccard", "tenure_gap_ideal", "tz_overlap_hours",
            "same_department", "same_office", "second_career_both"]
HOLDOUT_COHORT = 4
MIN_MATCHES = 30   # evidence rule: a yes/no input needs at least this many matches on each side


def phase(week: pd.Series) -> pd.Series:
    """Piecewise baseline: onboarding, middle, late program."""
    return pd.cut(week, bins=[0, 6, 13, PROGRAM_WEEKS],
                  labels=["1_wk1-6", "2_wk7-13", "3_wk14-26"])


def load_person_period(con) -> pd.DataFrame:
    pp = con.execute("""
        SELECT w.match_id, w.week, w.dropped::INT AS dropped,
               m.cohort, m.mentor_id, m.mentee_id, m.tenant,
               m.goal_jaccard, m.tenure_gap_ideal, m.tz_overlap_hours,
               m.same_department, m.same_office, m.second_career_both
        FROM match_weeks w JOIN matches m USING (match_id)
    """).df()
    pp["phase"] = phase(pp["week"])
    return pp


def usable_features(pp: pd.DataFrame) -> list:
    """Drop yes/no inputs with too few matches on either side to estimate.
    With tiny groups (e.g. 6 pairs, none dropped) the estimate runs off to infinity."""
    per_match = pp.drop_duplicates("match_id")
    keep = []
    for f in FEATURES:
        if per_match[f].nunique() <= 2:
            if min((per_match[f] == 1).sum(), (per_match[f] == 0).sum()) < MIN_MATCHES:
                continue
        keep.append(f)
    return keep


def fit(pp: pd.DataFrame):
    feats = usable_features(pp)
    model = smf.logit("dropped ~ C(phase) + " + " + ".join(feats), data=pp).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pp["mentor_id"]})
    model.features = feats
    return model


def predict_retention(model, pairs: pd.DataFrame) -> np.ndarray:
    """P(still active at week 26) = product of (1 - weekly hazard) across all weeks."""
    surv = np.ones(len(pairs))
    weeks = pd.Series(range(1, PROGRAM_WEEKS + 1))
    for wk, ph in zip(weeks, phase(weeks)):
        d = pairs[model.features].copy()
        d["phase"] = pd.Categorical([ph] * len(d), categories=phase(weeks).cat.categories)
        surv *= 1 - model.predict(d).to_numpy()
    return surv


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Probability a retained match outscores a dropped one (Mann-Whitney)."""
    ranks = pd.Series(score).rank().to_numpy()
    n1, n0 = y.sum(), len(y) - y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    con = duckdb.connect(str(DB_PATH))
    pp = load_person_period(con)
    matches = con.execute("""
        SELECT m.*, CASE WHEN BOOL_OR(w.dropped) THEN 0 ELSE 1 END AS retained
        FROM matches m JOIN match_weeks w USING (match_id)
        GROUP BY ALL
    """).df()

    # ---- 5a/5b: fit on everything, compare with the hidden truth ----
    full = fit(pp)
    used = full.features
    ci = full.conf_int()
    rec = pd.DataFrame({
        "true": [TRUE_EFFECTS[f] for f in used],
        "estimate": full.params[used].round(2).to_numpy(),
        "ci95_low": ci.loc[used, 0].round(2).to_numpy(),
        "ci95_high": ci.loc[used, 1].round(2).to_numpy(),
    }, index=used)
    rec["true_in_ci"] = (rec["true"] >= rec["ci95_low"]) & (rec["true"] <= rec["ci95_high"])
    print(f"5a/5b  Discrete-time survival model: {pp['match_id'].nunique()} matches, "
          f"{len(pp):,} match-weeks, {int(pp['dropped'].sum())} dropouts")
    print("Log-odds of weekly dropout (negative = stickier). Truth is known only because data is synthetic.")
    print(rec.to_string())
    for f in sorted(set(FEATURES) - set(used)):
        n = int(matches[f].sum())
        print(f"Excluded {f}: only {n} matches have it (minimum {MIN_MATCHES}). "
              "Report as 'promising, not yet supported' and collect more data.")

    # ---- 5c: out-of-sample, train cohorts 1-3, test cohort 4 ----
    train = fit(pp[pp["cohort"] != HOLDOUT_COHORT])
    test = matches[matches["cohort"] == HOLDOUT_COHORT].copy()
    test["predicted"] = predict_retention(train, test)
    test["heuristic"] = heuristic_score(test)
    y = test["retained"].to_numpy()
    print(f"\n5c  Holdout cohort {HOLDOUT_COHORT}: {len(test)} matches, "
          f"{y.mean():.1%} retained at week {PROGRAM_WEEKS}")
    print(f"    AUC, survival model:  {auc(y, test['predicted'].to_numpy()):.3f}")
    print(f"    AUC, heuristic score: {auc(y, test['heuristic'].to_numpy()):.3f}")
    test["risk_band"] = pd.qcut(test["predicted"].rank(method="first"), 3,
                                labels=["lowest predicted", "middle", "highest predicted"])
    print("    Calibration:")
    print(test.groupby("risk_band", observed=True)
              .agg(n=("match_id", "size"),
                   predicted=("predicted", "mean"),
                   observed=("retained", "mean"))
              .round(3).to_string())

    # ---- 5d: re-optimize on predicted retention ----
    cands = load_candidates(con)
    cands["predicted_retention"] = predict_retention(full, cands)
    rows = []
    for label, score in [("ilp on heuristic (today)", "heuristic_score"),
                         ("ilp on survival model", "predicted_retention"),
                         ("ilp on truth (ceiling)", "expected_retention")]:
        a = pd.concat([solve_ilp(c, score) for _, c in cands.groupby("tenant")])
        check_rules(a)
        rows.append({"assignment": label, "matched": len(a),
                     "mean_true_retention": round(a["expected_retention"].mean(), 3),
                     "pct_same_office": round(a["same_office"].mean(), 2)})
    base = rows[0]["mean_true_retention"]
    ceiling = rows[2]["mean_true_retention"]
    print("\n5d  Re-optimized assignments, judged on true expected retention")
    print(pd.DataFrame(rows).to_string(index=False))
    gained = (rows[1]["mean_true_retention"] - base) / (ceiling - base)
    print(f"    The survival model captures {gained:.0%} of the possible improvement.")

    con.execute("CREATE OR REPLACE TABLE candidate_predictions AS "
                "SELECT tenant, mentor_id, mentee_id, heuristic_score, predicted_retention FROM cands")
    con.close()


if __name__ == "__main__":
    main()
