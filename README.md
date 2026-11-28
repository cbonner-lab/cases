# Gather: constrained matching prototype

Prototype for forming mentoring pairs and peer groups under program rules, learning what predicts a sticky match, and re-optimizing on that prediction. All data is synthetic.

## Setup

```
pip install -r requirements.txt
python data/generate.py     # step 1: members, historical matches, weekly outcomes
python models/score.py      # step 2: heuristic score + audit against outcomes
python models/pairs.py      # step 3: greedy vs Hungarian vs ILP, plus oracle ceiling
python models/survival.py   # step 5: survival model, holdout test, re-optimize
```

## Tables (data/gather.duckdb)

|Table|Grain|Purpose|
|-|-|-|
|members|member|Inputs the algorithm may use. No demographic fields.|
|audit\_attrs|member|Held-out attribute for fairness checks only. Never a model input.|
|matches|historical pair|Pair features plus the true simulated hazard (for validation only).|
|match\_weeks|pair x week|Person-period table: attendance and dropout until dropout or week 26.|
|candidate\_scores|eligible pair|Every within-tenant mentor-mentee pair with its heuristic score. Feeds step 3.|

## Design notes

* **Tenant isolation:** candidate pairs are only built within a firm.
* **Hidden truth:** `TRUE\_EFFECTS` in `generate.py` sets what actually drives dropout. `same\_office` has zero true effect, but the heuristic weights it heavily. The audit in step 2 should flag it.
* **Historical matching was biased** toward same-office pairs (mimicking hand matching), so simple comparisons can be confounded. The multivariable survival model in step 5 handles this properly.
* **Small samples on purpose:** `second\_career\_both` has only a handful of pairs, illustrating a real signal you can't yet claim.



## Next steps

3. ~~`models/pairs.py`~~ done: writes the `assignments` table
4. `models/groups.py`: peer groups with CP-SAT
5. ~~`models/survival.py`~~ done: writes `candidate\_predictions`. Inputs with fewer than 30 matches on either side are excluded (see MIN\_MATCHES).
6. `eval/compare.py`, `eval/fairness.py`





### \## Progress log

\- Steps 1-3: synthetic data, heuristic audit, pairs optimizer

\- Step 5: discrete-time survival model, holdout test, re-optimization

