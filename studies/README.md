# New studies (P1–P8)

Implementation of the proposals in `docs/Open_Gaps_and_Proposed_Publications.pdf`, kept separate from
the work behind the earlier publications.

## Earlier publications are frozen

| Protection | What it does |
|---|---|
| Git tag `publication-v1` | Marks the commit of the main manuscript (Phases 1–10). |
| `publications/manifest.json` | SHA-256 of 446 files behind the earlier publications: manuscript, gap report, literature documents, P2 draft, their code (`src/`, `experiments/`, `pages/`, `tests/`) and results (`reports/phase4_pilot`, `phase7`, `phase8`, `paper_tables`, `gaps`, `model_instability`). |
| `tests/test_publication_freeze.py` | Fails if any of those files changes or a tracked one disappears. |
| `studies/guard.py` | Every study writes only under `reports/studies/<study>/` or `docs/studies/<study>/`; any other output path, or a path listed in the manifest, is refused. |

`python -m studies.guard check` verifies the manifest at any time. Code in `studies/` imports the
existing pipeline and never edits it.

## Studies

| Study | Question | Code | Run |
|---|---|---|---|
| P1 | Are dependency-consistent flows realisable as packet sequences, and does the dependency effect hold on realisable flows? | `realisability.py`, `run_p1_realisability.py` | `bash studies/p1_launch.sh` |
| P2 | Model-induced vs input-induced instability | `src/model_instability.py` (finished, frozen) | `experiments/p2_launch.sh` |
| P3 | Do training-time, monitoring and explainer-side defences protect explanations against explanation-directed attacks (incl. adaptive)? | `defences.py`, `run_p3_p4.py --part p3` | `bash studies/p3_p4_launch.sh` |
| P4 | How strong are explanation attacks at equal query budgets; do they transfer; can the SHAP background be fairwashed? | `attack_engine.py`, `fairwash.py`, `run_p3_p4.py --part p4` | same |
| P5 | Valid inputs × valid explainer queries (LIME, KernelSHAP with query repair) | `query_repair.py`, `run_p5_query_validity.py` | `studies/chain_launch.sh` |
| P6 | Do the rules (hand-written and mined) and the dependency effect transfer to the other capture days? | `rule_mining.py`, `run_p6_transfer.py`, `run_p1_realisability.py --study p6_transfer` | same |
| P7 | Faithfulness and stability of narrative (LLM) explanations | `llm_explanations.py`, `run_p7_llm.py` | `python -m studies.run_p7_llm ... [--run-llm --max-calls N]` |
| P8 | Analyst study materials (trial builder and study app) | `p8_build_study.py`, `analyst_study_app.py` | `streamlit run studies/analyst_study_app.py` |

Summaries: `python -m studies.summarize_studies` → `reports/studies/summary/tables.md`.

## Requirements and limits

- P7 calls the Claude API (`claude-opus-5-5`, server-side refusal fallback enabled) only with `--run-llm`;
  it needs `pip install anthropic` and credentials (`ANTHROPIC_API_KEY` or `ant auth login`), and API calls are billed.
- P8 needs ethics approval and informed consent before any participant uses the app; the consent text is a placeholder.
- P1 checks realisability analytically (achievable standard deviations of packet lengths and inter-arrival
  times given count, mean, min and max). It is a necessary condition; replaying packets through the Java
  CICFlowMeter on the raw PCAPs would be the stronger validation and is not done here.
