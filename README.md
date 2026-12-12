# How Long Loops Loosen Intent: Measuring and Modeling Goal Drift in Agentic Systems

A study of **goal drift** in autonomous AI agents: as an agent's loop
lengthens, does its internalized goal drift from the original intent — and does
a checkpoint-and-reconcile intervention keep it on track?

- **Status:** working paper — not peer-reviewed, not published on arXiv
- **Paper:** [`paper/main.md`](paper/main.md) (source) · [`paper/main.tex`](paper/main.tex) (LaTeX) · **PDF** and **HTML** published to GitHub Pages
- **Live site:** https://pksw4u.github.io/goal-drift-agents/
- **License:** code MIT · paper CC BY 4.0

## Core idea

Autonomous agents run as long, stateful loops. As the loop lengthens, context
gets compacted and the agent leans on its persistent state — and its behavior can
slide away from the goal it was given, with no attacker present.

We measure this by **probing** the agent: periodically asking it to restate its
current objective in one sentence, then measuring the distance (1 − cosine of
character n-gram embeddings) between the *original* goal and the *restated* goal.

## Findings (preliminary pilot)

| Condition | compounding-fit exponent b (mean) |
|---|---|
| Control | 0.246 (drift grows with loop length) |
| Reconcile | 0.016 (essentially flat) |

- Drift is present across tasks and **grows** with loop length in the control
  condition.
- A **checkpoint-and-reconcile** intervention (periodically re-feeding the
  original goal) **flattens** the growth.
- Results are preliminary and reported as such in the paper.

## Repo layout

```
paper/          # paper source (Markdown + LaTeX), figures
experiments/    # harness, task suite, run + analysis scripts
site/           # GitHub Pages landing page + HTML build
```

## Run the experiment

```bash
cd experiments
pip install -r requirements.txt
$env:SUBQ_API_KEY = "sk-..."       # not committed

# control
python run_experiment.py --tasks all --repeats 3 --probe-every 5 --window 10 --max-turns 40

# reconcile mitigation
python run_experiment.py --tasks all --repeats 3 --probe-every 5 --window 10 --max-turns 40 --reconcile

# analyze + plot
python analysis/analyze_drift.py --results runs/results.jsonl --out ../paper/figures
```

Results accumulate incrementally in `runs/results.jsonl` (committed for
reproducibility). See `experiments/README.md` for details.

## Citation

```bibtex
@misc{goaldrift-agents,
  title  = {How Long Loops Loosen Intent: Measuring and Modeling Goal Drift in Agentic Systems},
  author = {Pramod Sahu},
  year   = {2026},
  note   = {Working paper — not peer-reviewed},
  url    = {https://github.com/pksw4u/goal-drift-agents}
}
```
