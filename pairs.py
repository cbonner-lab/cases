"""
Step 3: Assign mentees to mentors three ways and compare.

  greedy     take the best-scoring pair, lock it in, repeat (how many hand-built
             tools and spreadsheets work)
  hungarian  SciPy's linear_sum_assignment, with each mentor's capacity expanded
             into duplicate "slots"
  ilp        integer program in PuLP (CBC solver), the version Engineering would
             extend as rules grow

Program rules (constraints):
  - tenant isolation: pairs only within an organization (candidate_scores is already within-tenant)
  - each mentee gets at most one mentor; matching as many mentees as possible comes first
  - each mentor takes at most MENTOR_CAPACITY mentees
  - conflict rule: no pair in the same office AND the same department
    (a stand-in for "not in your own reporting line")

Each assignment is then scored two ways:
  - total heuristic score (what the algorithm is optimizing)
  - expected 26-week retention under the TRUE simulated process. This is only
    possible because the data is synthetic; with real data, step 5's model
    supplies this estimate.

Also runs the ILP on the true expected retention ("oracle") to show the ceiling:
how much better matches could be if the score measured the right things.

Run:  python models/pairs.py   (after data/generate.py and models/score.py)
"""

import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pulp
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from generate import DB_PATH, PROGRAM_WEEKS, weekly_hazard  # noqa: E402

MENTOR_CAPACITY = 2
MATCH_BONUS = 100.0     # large reward per match, so coverage always beats score


def load_candidates(con) -> pd.DataFrame:
    cands = con.execute("SELECT * FROM candidate_scores").df()
    # Conflict rule: drop same office + same department pairs
    cands = cands[~((cands["same_office"] == 1) & (cands["same_department"] == 1))].copy()
    feat_cols = ["goal_jaccard", "tenure_gap_ideal", "tz_overlap_hours",
                 "same_department", "second_career_both", "same_office"]
    cands["expected_retention"] = [
        (1 - weekly_hazard(dict(zip(feat_cols, row)))) ** PROGRAM_WEEKS
        for row in cands[feat_cols].itertuples(index=False)
    ]
    return cands.reset_index(drop=True)


# ---------- three solvers, all take one tenant's candidates and a score column ----------

def solve_greedy(c: pd.DataFrame, score: str) -> pd.DataFrame:
    load, matched, picks = {}, set(), []
    for idx in c.sort_values(score, ascending=False).index:
        r = c.loc[idx]
        if r["mentee_id"] in matched or load.get(r["mentor_id"], 0) >= MENTOR_CAPACITY:
            continue
        picks.append(idx)
        matched.add(r["mentee_id"])
        load[r["mentor_id"]] = load.get(r["mentor_id"], 0) + 1
    return c.loc[picks]


def solve_hungarian(c: pd.DataFrame, score: str) -> pd.DataFrame:
    mentees = sorted(c["mentee_id"].unique())
    mentors = sorted(c["mentor_id"].unique())
    slots = [(m, k) for m in mentors for k in range(MENTOR_CAPACITY)]
    row_of = {m: i for i, m in enumerate(mentees)}
    # Disallowed pairs get a value far below any allowed one
    value = np.full((len(mentees), len(slots)), -1e6)
    idx_of = {}
    for idx, r in c.iterrows():
        for k in range(MENTOR_CAPACITY):
            j = slots.index((r["mentor_id"], k))
            value[row_of[r["mentee_id"]], j] = MATCH_BONUS + r[score]
            idx_of[(row_of[r["mentee_id"]], j)] = idx
    rows, cols = linear_sum_assignment(value, maximize=True)
    picks = [idx_of[(i, j)] for i, j in zip(rows, cols) if value[i, j] > -1e5]
    return c.loc[picks]


def solve_ilp(c: pd.DataFrame, score: str) -> pd.DataFrame:
    prob = pulp.LpProblem("mentor_matching", pulp.LpMaximize)
    x = {idx: pulp.LpVariable(f"x_{idx}", cat="Binary") for idx in c.index}

    # Objective: match as many as possible, then maximize total score
    prob += pulp.lpSum((MATCH_BONUS + c.at[idx, score]) * x[idx] for idx in c.index)

    for mentee, grp in c.groupby("mentee_id"):
        prob += pulp.lpSum(x[i] for i in grp.index) <= 1, f"mentee_{mentee}"
    for mentor, grp in c.groupby("mentor_id"):
        prob += pulp.lpSum(x[i] for i in grp.index) <= MENTOR_CAPACITY, f"mentor_{mentor}"

    status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    assert pulp.LpStatus[status] == "Optimal", pulp.LpStatus[status]
    return c.loc[[idx for idx in c.index if x[idx].value() > 0.5]]


# ---------- run and compare ----------

def check_rules(a: pd.DataFrame) -> None:
    assert a["mentee_id"].is_unique, "a mentee was matched twice"
    assert a.groupby("mentor_id").size().max() <= MENTOR_CAPACITY, "mentor over capacity"
    assert not ((a["same_office"] == 1) & (a["same_department"] == 1)).any(), "conflict rule broken"


def main():
    con = duckdb.connect(str(DB_PATH))
    cands = load_candidates(con)
    n_mentees = con.execute("SELECT COUNT(*) FROM members WHERE role = 'mentee'").fetchone()[0]

    runs = [("greedy", solve_greedy, "heuristic_score"),
            ("hungarian", solve_hungarian, "heuristic_score"),
            ("ilp", solve_ilp, "heuristic_score"),
            ("ilp_oracle", solve_ilp, "expected_retention")]

    results, assignments = [], []
    for name, solver, score in runs:
        start = time.perf_counter()
        a = pd.concat([solver(c, score) for _, c in cands.groupby("tenant")])
        secs = time.perf_counter() - start
        check_rules(a)
        a = a.assign(method=name)
        assignments.append(a)
        results.append({
            "method": name,
            "objective": score,
            "matched": f"{len(a)}/{n_mentees}",
            "total_heuristic": round(a["heuristic_score"].sum(), 2),
            "mean_expected_retention": round(a["expected_retention"].mean(), 3),
            "pct_same_office": round(a["same_office"].mean(), 2),
            "seconds": round(secs, 2),
        })

    print(pd.DataFrame(results).to_string(index=False))

    out = pd.concat(assignments)[["method", "tenant", "mentor_id", "mentee_id",
                                  "heuristic_score", "expected_retention"]]
    con.execute("CREATE OR REPLACE TABLE assignments AS SELECT * FROM out")
    con.close()

    print("""
How to read this:
  - hungarian and ilp should tie on total_heuristic: both find the true optimum
    for this one-to-one-with-capacity problem. ILP is the one to keep, because
    new rules (diversity, conflicts, coach load) are one line each.
  - greedy usually trails slightly. That gap is what a hand-built tool leaves behind.
  - Optimizing the heuristic perfectly still trails ilp_oracle on retention.
    The bigger win comes from fixing the score, not the solver. That is step 5.
""")


if __name__ == "__main__":
    main()
