"""
Step 2: Heuristic compatibility score (stand-in for "the algorithm as it works today").

1. Builds every eligible mentor-mentee pair within a tenant (tenant isolation).
2. Scores each pair with HAND-SET weights.
3. Writes candidate_scores to the database for the optimizer in step 3.
4. Audits the heuristic against historical outcomes: does a higher score
   actually go with stickier matches, and which inputs carry real signal?

Run:  python models/score.py   (after data/generate.py)
"""

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from generate import DB_PATH, pair_features  # noqa: E402

# Hand-set weights, the kind of thing a product team picks by intuition.
# Note same_office gets heavy weight; the audit should flag that.
HEURISTIC_WEIGHTS = {
    "goal_jaccard": 0.30,
    "same_office": 0.30,
    "same_department": 0.20,
    "tenure_gap_ideal": 0.10,
    "tz_overlap_hours": 0.10 / 8,     # scaled so 8 hours of overlap = 0.10
    "second_career_both": 0.0,        # not used today
}

FEATURES = list(HEURISTIC_WEIGHTS)


def heuristic_score(df: pd.DataFrame) -> pd.Series:
    return sum(HEURISTIC_WEIGHTS[f] * df[f] for f in FEATURES)


def build_candidates(members: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tenant, t in members.groupby("tenant"):
        mentors = t[t["role"] == "mentor"]
        mentees = t[t["role"] == "mentee"]
        for _, mentor in mentors.iterrows():
            for _, mentee in mentees.iterrows():
                rows.append({"tenant": tenant,
                             "mentor_id": int(mentor["member_id"]),
                             "mentee_id": int(mentee["member_id"]),
                             **pair_features(mentor, mentee)})
    cands = pd.DataFrame(rows)
    cands["heuristic_score"] = heuristic_score(cands).round(4)
    return cands


def audit_heuristic(con) -> None:
    hist = con.execute("""
        SELECT m.*,
               w.weeks_observed,
               CASE WHEN w.dropped_any THEN 0 ELSE 1 END AS retained_26wk,
               w.attend_rate_6wk
        FROM matches m
        JOIN (SELECT match_id,
                     MAX(week) AS weeks_observed,
                     BOOL_OR(dropped) AS dropped_any,
                     AVG(CASE WHEN week <= 6 THEN attended::INT END) AS attend_rate_6wk
              FROM match_weeks GROUP BY match_id) w USING (match_id)
    """).df()
    hist["heuristic_score"] = heuristic_score(hist)

    print("\nRetention by heuristic score quartile (historical matches)")
    hist["score_q"] = pd.qcut(hist["heuristic_score"].rank(method="first"), 4,
                              labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    print(hist.groupby("score_q", observed=True)
              .agg(n=("match_id", "size"),
                   retained_26wk=("retained_26wk", "mean"),
                   attend_6wk=("attend_rate_6wk", "mean"),
                   mean_weeks=("weeks_observed", "mean"))
              .round(3).to_string())

    print("\nWhich inputs carry signal? Retention difference, feature high vs low")
    rows = []
    for f in FEATURES:
        cut = hist[f].mean() if hist[f].nunique() > 2 else 0.5
        hi = hist.loc[hist[f] > cut, "retained_26wk"]
        lo = hist.loc[hist[f] <= cut, "retained_26wk"]
        if len(hi) and len(lo):
            diff = hi.mean() - lo.mean()
            se = np.sqrt(hi.var() / len(hi) + lo.var() / len(lo))
            rows.append({"feature": f, "heuristic_weight": HEURISTIC_WEIGHTS[f],
                         "n_high": len(hi), "n_low": len(lo),
                         "retention_diff": round(diff, 3),
                         "ci95_low": round(diff - 1.96 * se, 3),
                         "ci95_high": round(diff + 1.96 * se, 3),
                         # Wald intervals are unreliable with tiny groups; flag rather than trust
                         "note": "too few to judge" if min(len(hi), len(lo)) < 30 else ""})
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nRead it this way: a heavy weight with an interval spanning zero is a candidate for noise.")


def main():
    con = duckdb.connect(str(DB_PATH))
    members = con.execute("SELECT * FROM members").df()
    members["goals"] = members["goals"].apply(list)

    cands = build_candidates(members)
    con.execute("CREATE OR REPLACE TABLE candidate_scores AS SELECT * FROM cands")
    print(f"Scored {len(cands):,} eligible mentor-mentee pairs (within tenant only)")

    audit_heuristic(con)
    con.close()


if __name__ == "__main__":
    main()
