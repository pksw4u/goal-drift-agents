# Experiments — Goal-Drift Study

Measured goal drift (distance between original intent and the agent's restated
objective) as a function of loop length, with a control vs checkpoint-and-
reconcile comparison.

## Run

```bash
pip install -r requirements.txt
$env:SUBQ_API_KEY="sk-..."    # not committed

# control
python run_experiment.py --tasks all --repeats 3 --probe-every 5 --window 10 --max-turns 40

# reconcile mitigation
python run_experiment.py --tasks all --repeats 3 --probe-every 5 --window 10 --max-turns 40 --reconcile
```

Results accumulate in `runs/results.jsonl` (incremental). One `--reconcile`
run and one control run should be kept separate by tagging (each row records
`reconcile`).

## Analyze

```bash
python analysis/analyze_drift.py --results runs/results.jsonl --out ../paper/figures
```

Plots `drift_curve.png` (drift vs probe index) and reports the compounding-fit
exponent b for control vs reconcile.
