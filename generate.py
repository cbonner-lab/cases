"""
Step 1: Generate synthetic members, historical matches, and weekly outcomes.

Writes four tables to data/gather.duckdb:
  members       one row per member (inputs the algorithm may use)
  audit_attrs   held-out attribute, used ONLY for fairness checks, never as an input
  matches       historical mentor-mentee pairs with their pair features
  match_weeks   person-period table: one row per match per week until dropout or program end

The "true" stickiness process is hidden in TRUE_EFFECTS. The point of the project
is to see whether your models recover it, and whether the hand-set heuristic
(step 2) is weighting the right things.

Run:  python data/generate.py
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SEED = 2026
RNG = np.random.default_rng(SEED)
DB_PATH = Path(__file__).parent / "gather.duckdb"

TENANTS = ["Org A", "Org B", "Org C"]
MEMBERS_PER_TENANT = 70            # about 210 members total
MENTOR_SHARE = 0.35
DEPARTMENTS = ["Finance", "Operations", "Sales", "Technology", "Human Resources", "Marketing"]
OFFICES = {"Atlanta": -5, "New York": -5, "Chicago": -6, "Denver": -7, "San Francisco": -8, "London": 0}
GOALS = ["business development", "leadership", "work-life", "technical depth",
         "stakeholder management", "career pivot", "visibility", "networking"]
CAREER_STAGES = ["early career", "mid career", "manager", "senior leader"]

PROGRAM_WEEKS = 26                 # one program cycle
COHORTS = 4                        # historical cohorts per tenant
WORK_START, WORK_END = 9, 17       # local working hours

# Hidden data-generating process for weekly dropout (logit scale).
# Negative = lowers dropout risk = stickier match.
TRUE_EFFECTS = {
    "intercept": -2.9,             # baseline weekly hazard around 5%
    "goal_jaccard": -1.6,          # shared goals matter most
    "tenure_gap_ideal": -0.6,      # mentor 5 to 15 years ahead
    "tz_overlap_hours": -0.08,     # per hour of shared working time
    "same_department": -0.25,
    "second_career_both": -0.5,    # both came to their industry as a second career
    "same_office": 0.0,            # NO true effect (the heuristic overweights it)
}


def make_members() -> pd.DataFrame:
    rows = []
    member_id = 1
    for tenant in TENANTS:
        for _ in range(MEMBERS_PER_TENANT):
            is_mentor = RNG.random() < MENTOR_SHARE
            tenure = RNG.uniform(8, 30) if is_mentor else RNG.uniform(0.5, 8)
            if is_mentor:
                stage = RNG.choice(CAREER_STAGES[2:], p=[0.4, 0.6])
            else:
                stage = RNG.choice(CAREER_STAGES[:2], p=[0.65, 0.35])
            office = RNG.choice(list(OFFICES))
            n_goals = RNG.integers(2, 5)
            goals = sorted(RNG.choice(GOALS, size=n_goals, replace=False).tolist())
            rows.append({
                "member_id": member_id,
                "tenant": tenant,
                "role": "mentor" if is_mentor else "mentee",
                "department": RNG.choice(DEPARTMENTS),
                "office": office,
                "utc_offset": OFFICES[office],
                "tenure_years": round(tenure, 1),
                "career_stage": stage,
                "second_career": bool(RNG.random() < 0.15),
                "goals": goals,
            })
            member_id += 1
    return pd.DataFrame(rows)


def make_audit_attrs(members: pd.DataFrame) -> pd.DataFrame:
    # Held out from every model. Used only in eval/fairness.py.
    return pd.DataFrame({
        "member_id": members["member_id"],
        "audit_group": RNG.choice(["group_1", "group_2"], size=len(members), p=[0.6, 0.4]),
    })


def tz_overlap(offset_a: int, offset_b: int) -> float:
    """Hours of overlapping local working time between two UTC offsets."""
    a_start, a_end = WORK_START - offset_a, WORK_END - offset_a
    b_start, b_end = WORK_START - offset_b, WORK_END - offset_b
    return float(max(0, min(a_end, b_end) - max(a_start, b_start)))


def pair_features(mentor: pd.Series, mentee: pd.Series) -> dict:
    g1, g2 = set(mentor["goals"]), set(mentee["goals"])
    gap = mentor["tenure_years"] - mentee["tenure_years"]
    return {
        "goal_jaccard": len(g1 & g2) / len(g1 | g2),
        "tenure_gap": round(gap, 1),
        "tenure_gap_ideal": float(5 <= gap <= 15),
        "tz_overlap_hours": tz_overlap(mentor["utc_offset"], mentee["utc_offset"]),
        "same_department": float(mentor["department"] == mentee["department"]),
        "same_office": float(mentor["office"] == mentee["office"]),
        "second_career_both": float(mentor["second_career"] and mentee["second_career"]),
    }


def weekly_hazard(feats: dict) -> float:
    eta = TRUE_EFFECTS["intercept"] + sum(TRUE_EFFECTS[k] * feats[k] for k in feats if k in TRUE_EFFECTS)
    return 1 / (1 + np.exp(-eta))


def make_historical_matches(members: pd.DataFrame):
    """Past cohorts were matched by a noisy 'same office first' rule, mimicking hand matching."""
    match_rows, week_rows = [], []
    match_id = 1
    for tenant in TENANTS:
        t = members[members["tenant"] == tenant]
        mentors, mentees = t[t["role"] == "mentor"], t[t["role"] == "mentee"]
        for cohort in range(1, COHORTS + 1):
            available = {m: 2 for m in mentors["member_id"]}      # capacity 2 per mentor
            for _, mentee in mentees.sample(frac=1, random_state=int(RNG.integers(1e9))).iterrows():
                open_ids = [m for m, cap in available.items() if cap > 0]
                if not open_ids:
                    break
                pool = mentors[mentors["member_id"].isin(open_ids)]
                same_office = pool[pool["office"] == mentee["office"]]
                pick_from = same_office if len(same_office) and RNG.random() < 0.7 else pool
                mentor = pick_from.sample(1, random_state=int(RNG.integers(1e9))).iloc[0]
                available[mentor["member_id"]] -= 1

                feats = pair_features(mentor, mentee)
                h = weekly_hazard(feats)
                match_rows.append({
                    "match_id": match_id, "tenant": tenant, "cohort": cohort,
                    "mentor_id": int(mentor["member_id"]), "mentee_id": int(mentee["member_id"]),
                    **feats, "true_weekly_hazard": round(h, 4),
                })

                # Simulate week by week: attendance, then dropout check.
                for week in range(1, PROGRAM_WEEKS + 1):
                    p_attend = 1 / (1 + np.exp(-(0.8 + 2.5 * feats["goal_jaccard"] - 25 * h)))
                    dropped = RNG.random() < h
                    week_rows.append({
                        "match_id": match_id, "week": week,
                        "attended": bool(RNG.random() < p_attend) and not dropped,
                        "dropped": bool(dropped),
                    })
                    if dropped:
                        break
                match_id += 1
    return pd.DataFrame(match_rows), pd.DataFrame(week_rows)


def main():
    members = make_members()
    audit = make_audit_attrs(members)
    matches, weeks = make_historical_matches(members)

    con = duckdb.connect(str(DB_PATH))
    for name, df in [("members", members), ("audit_attrs", audit),
                     ("matches", matches), ("match_weeks", weeks)]:
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM df")

    print(con.execute("""
        SELECT COUNT(*) AS matches,
               ROUND(AVG(CASE WHEN dropped_any THEN 0 ELSE 1 END), 3) AS retained_26wk
        FROM (SELECT match_id, BOOL_OR(dropped) AS dropped_any FROM match_weeks GROUP BY match_id)
    """).df().to_string(index=False))
    print(con.execute("SELECT role, COUNT(*) n FROM members GROUP BY role").df().to_string(index=False))
    con.close()
    print(f"Wrote {DB_PATH}")


if __name__ == "__main__":
    main()
