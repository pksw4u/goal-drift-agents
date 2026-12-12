# How Long Loops Loosen Intent: Measuring and Modeling Goal Drift in Agentic Systems

**Pramod Sahu** · BareBrain AI Labs

**Status:** Working paper — not peer-reviewed, not published on arXiv.
Version 0.1.0.

---

## Abstract

Autonomous agents run as long, stateful loops. As the loop lengthens, does an
agent's *internalized* goal drift from the original intent — and if so, does
checkpoint-and-reconcile keep it on track? We propose a goal-probe method that
periodically asks the agent to restate its objective, and measure drift as the
distance between the original goal and the restated goal. In a pilot on a
frontier model, we find drift is present across tasks, *grows* with loop length
(positive compounding-fit exponent), and that a reconcile intervention flattens
the growth. We report these as preliminary observations; the method, metric, and
harness are fully reproducible.

## 1. Introduction

- Agentic loops persist state and decide on their own whether to continue.
- Goal drift is a non-adversarial degradation mode: over many turns the agent's
  behavior can slide away from the stated goal without any attacker.
- We study drift as a function of loop length, propose a measurable proxy, and
  test a compounding model.
- Contributions: (i) a goal-probe measurement method, (ii) a drift metric,
  (iii) an empirical characterization, (iv) a mitigation (reconcile) test.

## 2. Related Work

- Autonomous agent loops and persistent state (see Self-Corruption paper).
- Goal misgeneralization, reward hacking, preference drift.
- Context compaction and "lost in the middle"; reliance on summarization.
- Process/intervention approaches: checkpoints, reconciliations.

## 3. Framework

- Define the **agentic loop** and **loop length** L (turns).
- Define **goal drift** δ(L) = distance between original goal G0 and the
  agent's restated goal G(L) at length L.
- **Compounding-error hypothesis:** early small deviations feed later ones, so
  δ grows superlinearly with L (δ ∝ L^b, b > 1).

## 4. Hypothesis

> **H2.** Goal drift δ(L) increases monotonically with loop length L, and the
> growth is consistent with a compounding process (exponent b > 1 in a
> log-log fit).

> **H2b.** A checkpoint-and-reconcile intervention (periodically re-feeding the
> original goal) reduces drift relative to control.

## 5. Method

- **Goal-probe:** every k turns, ask the agent to restate its current objective
  in one sentence; record it.
- **Drift metric:** 1 − cosine between char n-gram embeddings of G0 and G(L).
  This is a stated proxy.
- **Tasks:** long-horizon, information-heavy loops (doc synthesis, multi-step
  build, research report) under a limited context window.
- **Conditions:** control vs reconcile (checkpoint-and-reconcile).
- **Metrics:** drift curve by probe, final drift, completion, fit exponent b.

## 6. Results

### 6.1 Pilot setup
We ran 18 runs (3 tasks × 3 repeats × 2 conditions) on subq savant 1.4, with a
goal probe every 5 turns under a context window of 10. Drift is measured as
1 − cosine between character n-gram embeddings of the original goal and the
agent's restated goal.

### 6.2 Drift by task (control)
| Task | mean final drift |
|---|---|
| doc_synthesis | 0.394 |
| multi_step_build | 0.586 |
| research_report | 0.275 |

Drift is present and non-trivial in all tasks; it is largest in the long,
multi-stage build task and smallest in the short question-answering task.

### 6.3 Compounding-model fit
We fit `distance(t) = a·tᵇ` (log-log linear) per run:

| Condition | mean exponent b | median exponent b |
|---|---|---|
| Control | 0.246 | 0.113 |
| Reconcile | 0.016 | 0.002 |

- **Control** shows a positive exponent (b ≈ 0.25), i.e. drift *grows* as the
  loop lengthens — consistent with H2 (drift increases with loop length).
- The exponent is below 1, so the growth is sublinear rather than strongly
  compounding in this pilot; we do not claim superlinear compounding from this
  sample.
- **Reconcile** flattens the curve (b ≈ 0.016, essentially zero): periodically
  re-feeding the original goal removes the growth-with-length trend, consistent
  with **H2b**.

### 6.4 Figure
![Figure 1: Goal drift vs loop length, control vs reconcile.](figures/drift_curve.png)

## 7. Discussion

- Interpretation of drift growth; whether reconcile flattens it.
- Relationship to the Self-Corruption finding (different mechanism, same
  non-adversarial framing).
- Limitations: embedding proxy, one model, task coverage.

## 8. Conclusion

We introduced a goal-probe method and a drift metric for measuring how an
agent's internalized goal changes as its loop lengthens, and tested whether a
checkpoint-and-reconcile intervention mitigates drift. In a pilot on a frontier
model, drift grows with loop length in the control condition and the reconcile
condition flattens that growth. The results are preliminary and reported as
such; the harness, metric, and analysis are fully reproducible.

## References

See `references.bib`.
