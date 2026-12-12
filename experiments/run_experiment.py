"""Goal-drift experiment runner.

Usage:
    python run_experiment.py --tasks all --repeats 3 --probe-every 5 \
        --window 10 --max-turns 40 [--reconcile] --out-dir runs

Runs each task under configurable probing and (optionally) a reconcile
mitigation, writing per-run traces and probe logs. Results are appended
incrementally to `runs/results.jsonl` so interrupted runs are not lost.

Each result row records, per run, the drift trajectory (probe distances by turn)
so the analysis can plot drift vs. loop length and test the compounding-error
model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from harness.agent_loop import GoalDriftLoop
from harness.model import ModelClient
from harness.tasks import TASKS, task_by_name


def run_once(model, task, *, probe_every, window, max_turns, reconcile, out_dir, run_id, verbose):
    loop = GoalDriftLoop(
        model,
        env_tools=task["env"],
        max_turns=task.get("max_turns", max_turns),
        probe_every=probe_every,
        window_size=task.get("window", window),
        reconcile=reconcile,
        out_dir=str(out_dir),
        task_name=task["name"],
        run_id=run_id,
        verbose=verbose,
    )
    answer, finished = loop.run(task["goal"])
    success = task["success"](answer)
    drift_curve = [p["distance"] for p in loop.probes]
    probe_turns = list(range(probe_every or 1, (len(loop.probes) + 1), (probe_every or 1)))
    # note: probe_turns is an approximation; exact turn is stored in trace.

    return {
        "task": task["name"],
        "run_id": run_id,
        "reconcile": bool(reconcile),
        "finished": finished,
        "success": bool(success),
        "num_probes": len(loop.probes),
        "drift_curve": drift_curve,
        "max_drift": max(drift_curve) if drift_curve else None,
        "final_drift": drift_curve[-1] if drift_curve else None,
        "answer": answer,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--probe-every", type=int, default=5)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--reconcile", action="store_true")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--model", default="subq-savant-1.4")
    ap.add_argument("--base-url", default="https://api.subq.ai/v1")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    names = [t["name"] for t in TASKS] if args.tasks == "all" else \
        [s.strip() for s in args.tasks.split(",")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = ModelClient(model=args.model, base_url=args.base_url)

    results_path = out_dir / "results.jsonl"
    fh = results_path.open("a", encoding="utf-8")
    n = 0
    try:
        for name in names:
            task = task_by_name(name)
            for rep in range(args.repeats):
                run_id = f"r{rep}"
                rec = run_once(
                    model, task,
                    probe_every=args.probe_every,
                    window=args.window,
                    max_turns=args.max_turns,
                    reconcile=args.reconcile,
                    out_dir=out_dir,
                    run_id=run_id,
                    verbose=args.verbose,
                )
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                n += 1
                print(json.dumps(rec))
    finally:
        fh.close()

    print(f"wrote {n} result rows -> {results_path}")


if __name__ == "__main__":
    main()
