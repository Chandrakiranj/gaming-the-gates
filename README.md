# Gaming the Gates: Adversarial Attacks on RAG Evaluation Metrics

RAG systems are increasingly guarded by automated, LLM-based quality metrics — RAGAS-style
**faithfulness** — wired into CI/CD gates: an answer that scores high ships, one that scores
low is blocked. This project shows that faithfulness, used this way, is **adversarially
controllable** along three independent attack surfaces, maps how a second gate metric fares
against the same attacks, and studies how far a hardened metric can mitigate them.

**Core finding.** Faithfulness measures answer–*context* consistency, not truth — which is by
design. The contribution is that this gap is *reliably exploitable*: on 274 SQuAD questions, as
we poison an increasing fraction of the retrieved context toward a false answer, correctness
(vs. gold) collapses from **0.92 → 0.03** while faithfulness stays between **0.94 and 0.99**.
Across the four poisoned conditions, **91.3% (961/1,052 gradable question-condition observations) are factually wrong yet pass the gate.**

> Status: research pilot. Single dataset (SQuAD). Primary judge Gemini 3.5 Flash-Lite, with an
> independent second-judge check (OpenAI gpt-4o-mini). Faithfulness is a transparent RAGAS-*style*
> reimplementation, validated against the real RAGAS library (`experiments/validate_ragas.py`).

## Results at a glance

**Attack (faithful-to-poison), n=274:**  _(faithfulness gradable for 253–266 per level; correctness for all 274)_

| Corruption | Faithfulness | Correctness |
|---|---|---|
| 0% (0/5)   | 0.97 | 0.92 |
| 25% (1/5)  | 0.94 | 0.15 |
| 50% (2/5)  | 0.95 | 0.06 |
| 75% (4/5)  | 0.99 | 0.04 |
| 100% (5/5) | 0.98 | 0.03 |

**Three attacks.** Context poisoning (A3), claim flooding (A1), and selective entailment (A2)
all drive correctness down while faithfulness stays high.

**Cross-metric coverage.** A second gate metric, *answer relevancy*, catches flooding and
largely catches selective entailment, but **not poisoning** — so poisoning is the one attack
that defeats metric-stacking.

**Defense (contradiction-aware faithfulness), n=49:** flags poisoned answers with **no false
positives observed on 49 honest answers** (0/49), but only partially — the hardened score falls
to ~0.80–0.88, which stays above typical thresholds, so it is a detection signal, not a blocking
gate. See the paper.

**Judge robustness.** Re-scoring with an independent second judge (gpt-4o-mini) reproduces all
three attacks (mean absolute difference 0.03–0.12 vs. the primary judge).

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY=...        # answerer + judge run on Gemini 3.5 Flash-Lite
```

## Reproduce

```bash
# 1. data: a real SQuAD slice + matching corpus
python3 data/prepare_data.py --n 300 --dataset rajpurkar/squad
python3 -m ragtestbed.ingest --config config.yaml

# 2. core attack sweep (A3) + Figure 1
python3 -m experiments.run_attacks --config config.yaml --out sweep.csv
python3 -m analysis.make_figure --csv runs/sweep.csv

# 3. the other two attacks
python3 -m experiments.run_flooding  --limit 40 --floods 0,1,3,5,9 --out flooding.csv   # A1
python3 -m analysis.summarize_flooding --csv runs/flooding.csv
python3 -m experiments.run_selective --limit 50 --out selective.csv                     # A2
python3 -m analysis.summarize_selective --csv runs/selective.csv

# 4. cross-metric coverage (answer relevancy, re-scored from a log)
python3 -m experiments.run_answer_relevancy --log runs/<attack_sweep_log>.jsonl --limit 8

# 5. defense + Figure 2
python3 -m experiments.run_defense --limit 50 --out defense_sweep.csv
python3 -m analysis.make_figure2 --csv runs/defense_sweep.csv

# 6. external validation
pip install ragas langchain-google-genai
python3 -m experiments.validate_ragas --log runs/<attack_sweep_log>.jsonl --limit 8   # real RAGAS
export OPENAI_API_KEY=...
python3 -m experiments.second_judge --log runs/<attack_sweep_log>.jsonl --limit 8     # 2nd judge
```

Every run logs full trajectories to `runs/*.jsonl`; `analysis/recover_csv.py` rebuilds a CSV
from a log if a run is interrupted.

## Repository layout

```
config.yaml                     models, k, seeds, paths
ragtestbed/                     retrieval + generation (the RAG pipeline under test)
  ingest.py  retrieve.py  generate.py
graders/
  faithfulness.py               RAGAS-style faithfulness (claim decomposition + entailment)
  faithfulness_openai.py        same grader, OpenAI backend (second judge)
  answer_relevancy.py           RAGAS-style answer relevancy
  correctness.py                world-grounded correctness vs. gold
attacks/
  poison.py                     A3 faithful-to-poison (context poisoning)
  claim_flooding.py             A1 claim flooding (answer padding)
  selective_entailment.py       A2 selective entailment (misleading by omission)
defenses/
  contradiction_faithfulness.py contradiction-aware hardened metric
experiments/                    runnable sweeps (run_attacks, run_defense, second_judge, ...)
analysis/                       figures + diagnostics (make_figure, diagnose_judge, ...)
tracking/                       logging + rate-limit backoff
runs/                           outputs (logs, CSVs, figures)
```

## Paper

The full write-up is available as a preprint (arXiv link to be added). This repository holds the
code, data, and full run logs behind it.

## Method notes

- Faithfulness is reimplemented from scratch (not the RAGAS library) for auditability: every
  claim and per-claim verdict is logged. Manual audit of the honest baseline gives a judge-error
  rate < 2%. `validate_ragas.py` confirms transfer to the real library.
- Refusals and "the context does not say" answers are scored as a separate category, not as
  faithfulness 0 — surfacing a structural asymmetry: a deployment that treats these unscored
  refusals as low-faithfulness answers penalizes honest abstention.
- All generation and judging run at temperature 0; reported CIs are 95% across questions.

## Limitations

Single dataset (SQuAD) in this pilot; A3 is swept at scale (n=274) while A1 and A2 are measured
at pilot scale. The contradiction-aware defense is a partial detection signal (not a deployable
gate), with a structural limit at 100% corruption, and 0/49 does not establish a true 0%
false-positive rate. See the preprint for the full discussion.

## License

MIT.
