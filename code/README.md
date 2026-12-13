# HackerRank Orchestrate December 2026 — Campaign Budget & Creative Agent

This directory contains an agentic campaign-planning solution and two-tier evaluator for the **"Are the Campaigns Working?"** challenge.

## Architecture Overview

1. **Temporal-Safe Data Layer (`data/db.py`):**
   - Read-only SQLite accessor across all 8 databases (`case_scopes`, `ad_limits`, `ads`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`) and `dataset/campaign_briefs/`.
   - Enforces strict `as_of` cutoffs:
     - `outcome_reports` and `secondary_reports` resolve the latest snapshot with `reported_on <= as_of`, marking unresolved or future-settling (`settles_on > as_of`) records as `"status": "pending"` with `null` values (`0` is reserved exclusively for confirmed zeros).
     - `ad_limits` resolves the latest operational cap with `reported_on <= as_of AND effective_on <= as_of`.
2. **Pre-Cached Multimodal Index (`media_indexer.py` -> `cache/media_index.json`):**
   - Indexes all 88 creative assets (`60 .jpg`, `28 .mp4`) once using PyAV keyframe extraction, `faster-whisper` audio transcription, and VLM structured scene/copy/timestamp analysis aligned to `video_segment_metrics`.
3. **Tools & Deterministic Solver (`tools.py`):**
   - Exposes `get_case_context`, `get_performance_evidence`, `get_ab_tests`, `get_creatives_and_segments`, `get_delivery_detail`, and `solve_and_check_allocation` (handling standard multi-ad-per-scope greedy optimization, discrete all-or-nothing block projections, custom net-value unit economics, worst-case unresolved-cohort bounds, and A/B test budget/deadline feasibility).
4. **LLM Agent, Key/Model Rotation & Self-Repair Loop (`agent.py` + `llm_client.py` + `verifier.py`):**
   - Pre-retrieves cutoff-enforced context/evidence, executes tool calls as needed, synthesizes structured JSON plans, and validates every output against `verifier.py` (schema, SQLite count agreement, scope/ad caps, eligibility, secondary limits, `source_id` existence, and budget reconciliation) with up to `MAX_REPAIR_TURNS` automated self-repair turns.
   - `llm_client.py` (`KeyModelRotator`) provides thread-safe rotation across multiple API keys (`GEMINI_API_KEYS` or `LLM_API_KEY`) and fallback models (`AGENT_FALLBACK_MODELS`).
   - Records complete per-case traces in `traces/<case_id>.json`.

## How Comparison Results Are Used

- **Completed A/B Tests (`status: "analyzed"`):** `db.py` fetches `ab_tests` with `reported_on <= as_of`, pooling deliveries across multi-delivery arms (`ab_tests` sharing `(comparison_id, arm_id)`). The agent reports both arms' primary/secondary outcomes and distinguishes isolated single-variable tests from confounded multi-element changes.
- **Proposed Follow-Up Tests (`status: "proposed"`):** When more evidence or a creative edit is requested, the agent isolates one variable, specifies `held_fixed` controls and a quantitative `decision_rule`, and uses `solve_and_check_allocation` to compute `estimated_cost_usd`, `available_for_test_usd` (`== unallocated_budget_usd`), `fits_budget`, and `fits_deadline` when prices/deadlines are specified.

## How the Evaluator Reviews Decisions

`evaluation/main.py` runs a two-tier audit over `output.csv` and `traces/`:
1. **Programmatic Audits (`evaluation/checks.py`):** Verifies **Evidence** (required tool calls, valid `source_id`s, zero post-`as_of` leakage), **Reasoning** (exact metric agreement with SQLite at `as_of`, test budget/deadline consistency), and **Decision** (eligibility, scope/ad caps, secondary metric limit compliance, and budget reconciliation).
2. **LLM-as-Judge Audits (`evaluation/judge.py`):** Reviews batches of 5 cases against ground-truth metrics, `ads_and_media`, and `video_segments` to verify creative timestamps/copy/image grounding, A/B confounding analysis, and completeness of `rationale`.

Outputs are written to `evaluation/evaluation.md` (one `PASS`/`WARN`/`FAIL` verdict per scored `case_id`) and `evaluation/usage_report.md`.

## Setup & Reproduction

### Prerequisites
- Python 3.11+
- Install dependencies from the repository root:
  ```bash
  pip install -r code/requirements.txt
  ```
- Create `.env` at the repository root (see `code/.env.example`) with your API key (`GEMINI_API_KEY` / `GEMINI_API_KEYS` or `OPENAI_API_KEY`) and model settings.

### Reproduce `output.csv`, Traces, and Evaluation Reports
Run from the repository root:

```bash
python code/main.py
```

Optional commands:
- Pre-index media assets (already cached in `code/cache/media_index.json`): `python code/media_indexer.py`
- Run 37-case sample calibration: `python code/main.py --sample`
- Re-run evaluator standalone: `python code/evaluation/main.py`

## Model Costs & Nondeterminism

- All LLM/VLM calls run with `temperature=0.0` and deterministic JSON verification/repair (`verifier.py`) + deterministic math (`tools.py`), which keeps numeric allocations, metrics, and caps highly reproducible.
- Minor wording differences in `rationale`, `creative_recommendations_json`, and `comparisons_json` descriptions can occur across runs due to LLM sampling variance and automatic fallback across configured Flash models on rate-limit events (`AGENT_FALLBACK_MODELS`).
- Exact call counts, input/output tokens, and estimated USD costs for the scored run are recorded in `evaluation/usage_report.md`.
