# Solution Plan — HackerRank Orchestrate December 2026 ("Are the Campaigns Working?")

## 1. Challenge & Dataset Audit Summary

### 1.1 Scale & Inputs (`dataset/`)
- **Scored requests:** `dataset/marketing_requests.csv` — **500** rows across **30** campaigns (`dataset/campaign_briefs/*.md`).
  - Objectives: `cost_per_outcome` (418), `net_value` (52; 36 with `outcome_value_usd`, 16 with terms in `question`/`brief`), `max_confirmed_outcomes` (30).
  - Secondary operators: `<=` (490), `>=` (10).
  - Budgets: `$120.00` to `$215.00` (all > 0 in scored set; note `sample_marketing_requests.csv` includes `$0` creative-only cases like `case_34`).
- **Worked samples:** `dataset/sample_marketing_requests.csv` (**37** requests) + `dataset/sample_output.csv` (**37** reference outputs).
- **8 SQLite databases:**
  1. `case_scopes.sqlite` (`case_scopes`, 1,239 rows): Maps `case_id` -> `scope_id`, `country`, `region`, `audience`, `platform`, `channel`, `device`, `os`, `language`, `age_band`, `eligible` (0/1), `max_spend_usd` (can be `$0`). Includes 45 scopes with `case_id IS NULL` (peer/reference scopes).
  2. `ad_limits.sqlite` (`ad_limits`, 792 rows): `(scope_id, ad_id)` operational caps (`max_spend_usd`, `remaining_capacity`, `effective_on`, `reported_on`, `reason`). **Critical:** 184 rows have `reported_on > as_of` or `effective_on > as_of`, and multiple rows can exist over time for the same `(scope_id, ad_id)` — must resolve the latest active limit with `reported_on <= as_of AND effective_on <= as_of`.
  3. `ads.sqlite` (`ads`, 221 rows): `ad_id`, `campaign_id`, `ad_copy`, `cta`, `media_path`, `ad_source` (`campaign` [207] vs `peer` [14]), `brand`.
  4. `delivery_report.sqlite` (`delivery_report`, 2,155 rows): `delivery_id`, `scope_id`, `delivery_date`, `impressions`, `clicks`, `interactions`, `video_starts`, `spend_usd`, `ad_id`. Note: 10 `(scope_id, ad_id)` pairs have multiple deliveries (multi-delivery A/B arms).
  5. `outcome_reports.sqlite` (`outcome_reports`, 4,571 rows): `report_id`, `delivery_id`, `event`, `stage` (`funnel` | `outcome`), `count`, `reported_on`, `settles_on`, `measurement_definition`. **Critical:** 167 `(delivery_id, event)` pairs have multiple snapshots (e.g. a later signed review replacing an earlier cumulative snapshot) — must select the latest snapshot with `reported_on <= as_of`, and treat `count IS NULL` / `settles_on > as_of` as `pending`. All `success_event` values in both CSVs match `outcome_reports.event` (`stage = 'outcome'`) 100%.
  6. `secondary_reports.sqlite` (`secondary_reports`, 2,193 rows): `report_id`, `delivery_id`, `metric`, `numerator`, `denominator`, `window_days`, `reported_on`, `settles_on`. **Critical:** 76 `(delivery_id, metric)` pairs have multiple snapshots over time — must select the latest with `reported_on <= as_of`. Pending reports have `numerator IS NULL` and `settles_on`. All `secondary_metric` values match 100%.
  7. `ab_tests.sqlite` (`ab_tests`, 210 rows, 98 distinct `comparison_id`s, `arm_01`/`arm_02`): Links via `delivery_id` to `delivery_report` / `case_scopes`, documenting `assignment_method`, `changed_element`, `held_fixed`, `reported_on`.
  8. `video_segment_metrics.sqlite` (`video_segment_metrics`, 594 rows across 270 deliveries): `segment_report_id`, `delivery_id`, `segment_start_ms`, `segment_end_ms`, `playbacks_at_start`, `playbacks_at_end`, `cta_clicks`, `reported_on`.
- **Media assets (`dataset/media/`):** 88 files (`60 .jpg`, `28 .mp4`; 80 unique `media_path`s referenced by 213 ads in `ads.sqlite`).

### 1.2 Observed Request Archetypes & Edge Cases
1. **Standard Constrained Allocation (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`):**
   - Rank eligible `(ad_variant_id, scope_id)` candidates that pass `secondary_limit_pct` (`<=` or `>=`) and have `confirmed` metrics by `as_of`.
   - Respect `case_scopes.eligible == 1`, `case_scopes.max_spend_usd` (including `$0` closed scopes), and active `ad_limits` (`max_spend_usd` and `remaining_capacity`).
   - Reconcile strictly: `sum(allocations_json[*].allocation_usd) + unallocated_budget_usd == budget_usd`.
2. **Temporal Cutoff (`as_of`) & Pending/Unavailable Handling:**
   - Never use reports with `reported_on > as_of` (or `ad_limits` with `effective_on > as_of` / `reported_on > as_of`) to justify today's allocation.
   - Emit `"status": "pending"`, `"value": null`, `"meets_limit": null` when a metric has not settled by `as_of`; never impute `0` for pending (`0` is strictly for a measured zero).
3. **Discrete Block Reservations & Economic Net-Value Math:**
   - Prompts specifying signed full-budget blocks ("no partial blocks"), `floor(quoted_budget / hist_spend * hist_outcomes)` projections, signed per-unit contributions (checking effective dates against `as_of`!), and `incentive_cost_usd` deductions. Leave budget unallocated if no block yields positive net value.
4. **Prompt-Specific Decision Rules & Uncertainty/Stress Tests:**
   - Minimum confirmed outcome thresholds (e.g., "at least N confirmed outcomes before funding").
   - Worst-case / bounded-uncertainty cohorts (e.g., unresolved adjudications where worst-case rate must stay under `secondary_limit_pct`).
   - Sensitivity / tolerance analysis requested in `rationale` (e.g., max tolerable failures/late orders in a cohort).
5. **Completed & Proposed A/B Comparisons (`comparisons_json`):**
   - `status: "analyzed"`: report both arms, counts/rates, whether deliveries are pooled (`ab_tests` spanning multiple deliveries), and whether the test isolated a single element or confounded multiple changes.
   - `status: "proposed"`: isolate one variable, state `held_fixed` and `decision_rule`, and when test prices/fees or a test-result deadline are given, compute `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` (keeping `unallocated_budget_usd` based on rollout allocations alone).
6. **Multimodal Creative Inspection & Peer Benchmarks (`creative_recommendations_json`):**
   - Inspect copy, `.jpg` images, `.mp4` videos, and `video_segment_metrics` to cite exact timestamps (`00:03–00:04`), visual composition (e.g., cup counts, on-screen CTAs), or copy lines/language alignment.
   - Evaluate peer ads (`ad_source = 'peer'`, e.g. specific `delivery_id` extracts) only as creative inspiration or valid benchmarks when goal, audience, offer/incentives, and measurement window match.

---

## 2. Target Architecture (`code/`)

Because the challenge explicitly penalizes purely deterministic or regex-based solutions and requires **evidence retrieval, multimodal interpretation, comparison reasoning, full evaluation verdicts, and token/cost reporting**, the solution combines **pre-cached VLM multimodal indexing + `as_of`-enforced SQLite tools + an LLM tool-using/structured agent + deterministic constraint verification + a two-tier evaluator**.

```text
code/
├── README.md                  # Setup, reproduction command, architecture & nondeterminism notes
├── pyproject.toml / requirements.txt
├── .env.example               # Template only (no secrets)
├── main.py                    # CLI entry point -> generates root output.csv, traces, evals, usage report
├── config.py                  # Model names, pricing table, paths, concurrency settings
├── cache/
│   └── media_index.json       # Pre-computed VLM/audio descriptions of all 88 media files
├── data/
│   └── db.py                  # Read-only SQLite + brief loader with strict as_of snapshot resolution
├── media_indexer.py           # One-time VLM + faster-whisper + av keyframe indexer for dataset/media/
├── tools.py                   # Agent tools (context, performance, ab_tests, creatives, delivery_detail, math solver)
├── verifier.py                # Deterministic schema, math, cutoff, cap, and reconciliation validator
├── agent.py                   # LLM agent orchestration, repair loop, trace recorder, token/cost tracker
├── traces/                    # Per-case JSON traces for the scored run (saved inside code/ for code.zip)
└── evaluation/
    ├── main.py                # Standalone evaluator runner (sample dev check + full 500-case evaluation)
    ├── checks.py              # Hard invariant & SQLite ground-truth verification checks
    ├── judge.py               # LLM-as-judge qualitative audit (creative claims, A/B isolation, rationale)
    ├── evaluation.md          # Generated: one Evidence/Reasoning/Decision verdict per scored case_id
    └── usage_report.md        # Generated: model calls, tokens, and estimated USD cost for the scored run
```

---

## 3. Detailed Module Design

### Phase 1 — Multimodal Pre-Indexing (`code/media_indexer.py`)
- **Why pre-index:** All 500 scored requests share the same 80 referenced media files (88 files total in `dataset/media/`). Indexing each image/video **once** avoids 500x redundant VLM calls while preserving rich, timestamp-grounded visual and audio evidence.
- **Images (`.jpg`, 60 files):** Send each image to the VLM to extract: main subject, count/arrangement of products, on-screen text/offers/badges, language, CTA button/text, background/setting, and potential policy/mismatch details.
- **Videos (`.mp4`, 28 files):**
  - Extract audio transcript with timestamps using `faster-whisper`.
  - Extract keyframes via `av` + `PIL` (e.g., at 0.5s intervals + exact `video_segment_metrics` boundary timestamps) and pass storyboard/frames + transcript to the VLM to produce a second-by-second timeline (opening shot, scene transitions, on-screen captions, product demo timestamps, CTA appearance, language).
- Store output in `code/cache/media_index.json`, keyed by `media_path`, and track indexing token usage in `usage_report.md` (or separately noted).

### Phase 2 — Temporal-Safe Data & Tool Layer (`code/data/db.py` & `code/tools.py`)
Every SQL query strictly enforces `as_of`:
1. `get_case_context(case_id)`:
   - Loads the CSV request row, matching `campaign_briefs/*.md`, all `case_scopes` rows for `case_id` (splitting `eligible == 1` vs `eligible == 0`), and active `ad_limits` rows (`reported_on <= as_of AND effective_on <= as_of`, latest per `(scope_id, ad_id)`). Also surfaces post-cutoff limits as "not yet effective as of `as_of`" metadata only if needed for explanation, clearly marked unavailable for today's decision.
2. `get_performance_evidence(case_id, as_of)`:
   - Joins `case_scopes` -> `delivery_report` -> `outcome_reports` (latest `reported_on <= as_of` per `(delivery_id, event)`) -> `secondary_reports` (latest `reported_on <= as_of` per `(delivery_id, metric)`).
   - Separates `stage = 'outcome'` (`event == success_event`) from `stage = 'funnel'` (supporting funnel counts).
   - Computes exact `cost_per_outcome`, `qualifying_outcomes`, `spend_usd`, `secondary` rate (`round(100 * numerator / denominator, 2)` when settled, `null` when pending/denom=0), and `meets_limit` (`true`/`false`/`null`).
   - Tags every record with its exact `source_id` (`scope_*`, `ad-limit_*`, `delivery_*`, `outcome-report_*`, `secondary-report_*`) so the agent never invents an ID.
3. `get_ab_tests(case_id, as_of)`:
   - Retrieves `ab_tests` rows linked to `case_id` where `reported_on <= as_of`, grouped by `comparison_id` and `arm_id`, computing per-delivery and pooled arm totals (spend, outcomes, cost/outcome, secondary numerator/denominator/rate, pending status).
4. `get_creatives_and_segments(case_id)`:
   - Fetches all campaign ads + peer ads (`ad_source = 'peer'`) for `campaign_id` from `ads.sqlite`, joins `code/cache/media_index.json`, and fetches `video_segment_metrics` (`reported_on <= as_of`) with computed playback retention and `cta_clicks / playbacks_at_start * 100`.
5. `get_delivery_detail(delivery_id, as_of)`:
   - Fetches full scope, ad, creative, delivery, outcome, and secondary records for any explicitly referenced delivery (including peer deliveries like `delivery_1977` or `delivery_1984`).
6. `compute_allocation_plan(...)`:
   - Deterministic optimization & scenario calculator that the agent invokes with candidate constraints (objective, eligible candidates, caps, optional minimum-outcome floor, optional discrete blocks, optional per-unit contribution/incentive, optional test cost/deadline) to return exact integer/USD allocations, `unallocated_budget_usd`, `fits_budget`, and `fits_deadline`.

### Phase 3 — Agent Orchestrator & Verifier (`code/agent.py` + `code/verifier.py`)
1. **Two-Stage Agentic Execution per Request:**
   - **Stage A (Investigation via Tool Calling):** The LLM reads the request `question`, `objective`, `as_of`, `decision_deadline`, `budget_usd`, and `secondary_*` rules, and calls the necessary tools (`get_case_context` and `get_performance_evidence` always; `get_ab_tests`, `get_creatives_and_segments`, `get_delivery_detail`, and `compute_allocation_plan` as triggered by the data/question).
   - **Stage B (Structured Plan Synthesis + Self-Repair):** Using the gathered tool evidence, the LLM emits a strict Pydantic/JSON object containing all 7 output fields (`allocations_json`, `unallocated_budget_usd`, `decision_metrics_json`, `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, `rationale`).
2. **Deterministic Verifier (`code/verifier.py`) + Repair Loop (max 2 retries):**
   - Checks JSON schema types, `null` vs `0` vs `[]` rules, exact `source_id` existence in retrieved evidence, `scope_id`/`ad_variant_id` validity, `eligible == 1`, `allocation_usd <= min(scope_cap, ad_limit_spend)`, `sum(allocations) + unallocated_budget_usd == budget_usd`, `meets_limit == true` for all funded placements, and exact agreement of `decision_metrics_json` values/statuses with SQLite at `as_of`.
   - Any violation is fed back to the LLM to repair cleanly (never hand-patching `output.csv`).
3. **Traceability & Usage Telemetry:**
   - Saves each case's full conversation, tool calls, tool outputs, verifier checks, and token counts to `code/traces/<case_id>.json`.
   - Aggregates exact per-model call counts, input/output tokens, and USD cost to generate `code/evaluation/usage_report.md`.

### Phase 4 — Two-Tier Evaluator (`code/evaluation/main.py`)
1. **Dev Benchmark on 37 Sample Cases (`sample_marketing_requests.csv` vs `sample_output.csv`):**
   - Measures exact match / F1 on `allocations_json`, `unallocated_budget_usd`, `decision_metrics_json` (values, statuses, `meets_limit`), `comparisons_json`, `creative_recommendations_json`, and `evidence_refs_json` coverage.
   - Used strictly to refine prompts, tool schemas, and verifier invariants without hardcoding case answers.
2. **Full Scored Evaluation (500 cases -> `code/evaluation/evaluation.md`):**
   - **Programmatic Audit (`checks.py`):**
     - *Evidence:* Required brief/scopes/outcomes/secondary/AB/creative tools called; zero post-`as_of` leakage; all cited `source_id`s verified.
     - *Reasoning:* All metric values, statuses, pooled AB calculations, and test feasibility (`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline`) match raw SQLite counts.
     - *Decision:* Budget reconciliation, eligibility, caps, and secondary limit strictly satisfied; objective optimization verified.
   - **LLM-as-Judge Audit (`judge.py`):**
     - Audits qualitative reasoning: creative timestamp/copy/image grounding, A/B confounding vs. isolation accuracy, peer benchmark validity, prompt-specific stress tests/floors, and rationale fidelity.
   - **Output:** Writes summary metrics plus **one verdict per scored `case_id`** (`PASS` / `WARN` / `FAIL` with Evidence, Reasoning, and Decision notes) to `code/evaluation/evaluation.md`.

---

## 4. Execution & Verification Roadmap
1. **Configure LLM/VLM Provider & `.env`:** Confirm provider/model choice and verify API connectivity (`code/config.py`).
2. **Build & Run `code/media_indexer.py`:** Index all 88 media files once into `code/cache/media_index.json` and spot-check video timestamps against `video_segment_metrics.sqlite`.
3. **Build `code/data/db.py`, `code/tools.py`, `code/verifier.py`, and `code/agent.py`.**
4. **Benchmark on 37 Sample Cases (`sample_marketing_requests.csv`):** Iterate on prompts/tools/verifier until sample alignment and schema checks pass cleanly.
5. **Build & Run `code/evaluation/main.py`:** Validate evaluator behavior on the 37 sample traces.
6. **Full 500-Case Run (`python code/main.py`):**
   - Generates `output.csv` at repository root (UTF-8, LF, 500 data rows, compact single-line JSON).
   - Saves scored agent traces in `code/traces/`.
   - Runs evaluator to produce `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.
7. **Package & Verify Submission Artifacts (`SUBMISSION.md`):**
   - Write `code/README.md` (setup, single reproduction command, comparison & evaluator explanation, nondeterminism notes).
   - Stage `code/` cleanly into `code.zip` (no `.env`, secrets, caches/venvs, or `dataset/`) and test-extract in a clean directory.
   - Finalize `log.txt` (UTF-8, LF), export coding-agent traces into `agent-trace.zip`, and bundle `chat_transcript.zip`.
   - Validate `output.csv` row count, header, `case_id` coverage, and JSON validity before uploading.
