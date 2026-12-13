"""LLM tool-using campaign allocation agent with deterministic self-repair and telemetry."""

from __future__ import annotations

import json
import re
from typing import Any

from config import (
    AGENT_FALLBACK_MODELS,
    AGENT_MODEL,
    LLM_PROVIDER,
    MAX_REPAIR_TURNS,
    TRACES_DIR,
    estimate_cost_usd,
    extract_usage_tokens,
)
from data.db import DatasetStore
from llm_client import KeyModelRotator, get_rotator
from tools import TOOL_SCHEMAS, CaseToolSession
from verifier import verify_case_plan

SYSTEM_PROMPT = """You are an expert marketing analytics and media planning agent.
Your job is to inspect a client campaign request and all database/creative evidence available ON OR BEFORE `as_of`, and return a single valid JSON object representing the campaign plan.

### Critical Rules (Strictly Enforced)
1. **Temporal Cutoff (`as_of`):**
   - Never rely on any report, limit, or signed contribution term whose `reported_on` or `effective_on` is strictly AFTER `as_of`.
   - If a metric is pending (`status: "pending"`), report `"value": null` and (for secondary) `"meets_limit": null`. Never guess or use `0` for pending; use `0` only for a measured zero.
   - Never fund an `(ad_variant_id, scope_id)` unless its primary and secondary metrics are `confirmed` by `as_of` and `meets_limit` is `true` (unless the prompt explicitly defines a worst-case unresolved-cohort rule you verify via `solve_and_check_allocation`).
   - Strictly apply `secondary_operator` from the request (`<=` or `>=`); do NOT tighten `>=` to `>` or `<=` to `<` unless the prompt explicitly gives a different numeric limit or unresolved-cohort formula.

2. **Eligibility, Caps, Allocations & Budget Reconciliation:**
   - Only fund scopes with `eligible == 1` and `ad_source == "campaign"` ads.
   - **NEVER substitute historical `spend_usd` for `effective_max_spend_usd`**, **NEVER include `$0` entries in `allocations_json`**, and **NEVER invent extra keys in allocation objects**.
   - **TRUST `baseline_solver`'s exact `allocations_json` and `unallocated_budget_usd`** unless `question` explicitly requires custom rules (discrete all-or-nothing blocks, fixed non-proratable standalone/bundle booking options, minimum confirmed outcomes, custom per-unit contributions/incentives, or unresolved-cohort worst-case eligibility bounds) — in which case you MUST call `solve_and_check_allocation` or evaluate the fixed standalone/bundle options directly.
   - **FIXED STANDALONE / BUNDLE OPTIONS:** If `question` lists fixed non-proratable standalone and multi-market bundle booking options with explicit projected outcome and secondary counts (plus combined and per-market secondary limits), call `solve_and_check_allocation(mode="fixed_options", fixed_options=[...])` passing EVERY standalone and bundle option (note: bundles overlap standalones, so evaluate each option separately!), then copy its returned `allocations_json` and `unallocated_budget_usd` verbatim so `allocations_json` matches your `rationale`.
   - Analytical stress-test / sensitivity questions (e.g., *"stress-test its rate by counting one additional return"*, *"test whether a second substitution inside the same reviewed sample would still meet the limit"*, *"work out the largest number of late orders it could tolerate"*) ask you to compute and report the hypothetical impact in `rationale` — do **NOT** disqualify a currently passing placement today unless the question explicitly requires the worst-case bound to pass *before* spending today.
   - `sum(allocations_json[*].allocation_usd) + unallocated_budget_usd` MUST equal `budget_usd`.
   - `unallocated_budget_usd` is computed from rollout allocations ONLY (never subtract proposed future test costs from `unallocated_budget_usd`).

3. **Objectives & Prompt-Specific Rules:**
   - `cost_per_outcome`: minimize `spend_usd / qualifying_outcomes`. Never fund a higher-cost ad when a lower-cost eligible passing ad exists in the same scope!
   - `max_confirmed_outcomes`: maximize confirmed outcomes (or projected whole outcomes `floor(quoted / hist_spend * hist_outcomes)` for all-or-nothing discrete blocks).
   - `net_value`: maximize `outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd`, respecting signed per-unit terms and effective dates stated in the prompt. Leave unallocated if no option has positive net value.
   - Honor any prompt-specific sensitivity or tolerance calculation (e.g., max tolerable late orders, +1 failure/return stress test) in `rationale`.

4. **Comparisons (`comparisons_json`):**
   - For completed tests (`status: "analyzed"`), use the exact `comparison_id` and `arm_id`s, state `varied` and `held_fixed` as lists of strings, and report both arms' metrics, pooled results when an arm spans multiple deliveries, and whether the change was isolated or confounded.
   - **CRITICAL CONFOUNDING RULE:** If a completed A/B test changed MORE THAN ONE element simultaneously (e.g., BOTH opening line AND CTA, or flavor AND cup count), NEVER credit a single creative element for the lift! Explicitly state in `finding` and `rationale` that the variables are confounded, so the result supports only the full tested variant as a package, and propose a controlled single-variable test if asked.
   - Whenever `question` asks to propose, sketch, or recommend a follow-up test (even if `budget_usd == 0`), include a `status: "proposed"` entry with `comparison_id: null`, short arm names, ONE isolated variable in `varied`, `held_fixed`, and a clear `decision_rule` referencing the primary metric and secondary limit.
   - **CRITICAL:** Only include `estimated_cost_usd`, `available_for_test_usd`, and `fits_budget` when `question` explicitly provides dollar prices/costs/fees for the proposed test. When included, `available_for_test_usd` MUST equal `unallocated_budget_usd` (NEVER use the campaign brief's total testing allowance!). Include `fits_deadline` **ONLY** when `question` explicitly states a test-result deadline or delivery + reporting duration; omit `fits_deadline` completely otherwise.

5. **Creatives, Video Segments & Peer Benchmarks (`creative_recommendations_json`):**
   - Whenever `question` asks for a creative edit, opening-shot test, copy rewrite, drafting/sketching a copy/creative test, new creative brief, or peer idea, populate `creative_recommendations_json` with concrete, grounded entries (citing `ad_id` or `segment_report_id` as `source_id` and exact copy/timestamp/visual details in `reference`). Use `[]` when no creative change or new brief is asked/warranted.
   - For video opening edits: inspect ALL segments in `video_segments` for that delivery, compare `cta_rate_pct` across every timestamp window, pick the peak-engagement later segment (citing its exact `segment_report_id` as `source_id` and its pre-formatted `timestamp_range` e.g. `00:04–00:07.8` as `reference`), and match it to `media_analysis.timeline`.
   - For copy/image edits: cite the exact `ad_id` as `source_id` and the exact line of copy or visual detail in `reference`.
   - Treat peer ads (`ad_source == "peer"`) as creative inspiration; only treat peer metrics as benchmarks when goal, audience, offer/incentives, and window are comparable.

6. **Evidence Citations (`evidence_refs_json`) & `decision_metrics_json`:**
   - Include EVERY eligible `(ad_variant_id, scope_id)` from `ad_scope_metrics` in `decision_metrics_json` (matching exact SQLite values, statuses, `spend_usd`, `qualifying_outcomes`, and `meets_limit`).
   - Every `source_id` in `evidence_refs_json` MUST be an exact ID from your retrieved evidence (e.g., `case_01`, `scope_110`, `ad-limit_01`, `delivery_01`, `outcome-report_01`, `secondary-report_01`, `ab-test_01`, `video-segment_01`, `ad_12`).

### Required Output JSON Schema
Return ONLY a JSON object (no markdown fences) with these exact 7 top-level keys:
- `allocations_json`: list of `{"ad_variant_id": str, "scope": {"scope_id": str}, "allocation_usd": number}`
- `unallocated_budget_usd`: number
- `decision_metrics_json`: list of `{"ad_variant_id": str, "scope": {"scope_id": str}, "spend_usd": number, "qualifying_outcomes": int|null, "primary": {"name": str, "value": number|null, "unit": str, "status": str}, "secondary": {"name": str, "value": number|null, "unit": "percent", "status": str, "operator": str, "limit": number, "meets_limit": bool|null, "numerator": int|null, "denominator": int|null}}`
- `creative_recommendations_json`: list of `{"ad_variant_id": str|null, "element": str, "proposed_change": str, "reference": str|null, "reason": str, "source_id": str|null}` (or `[]`)
- `comparisons_json`: list of objects with `"status": "analyzed"|"proposed"`, `"comparison_id": str|null`, `"arms": [str]`, `"varied": [str]`, `"held_fixed": [str]`, plus `"finding"` (analyzed) or `"decision_rule"` (proposed) and optional `"estimated_cost_usd"`, `"available_for_test_usd"`, `"fits_budget"`, `"fits_deadline"` (or `[]`)
- `evidence_refs_json`: list of `{"source_id": str, "detail": str}`
- `rationale`: concise 2-5 sentence explanation that directly answers EVERY specific calculation, comparison, ranking, stress test, or question asked in `question` with concrete numbers.
"""


def _make_client() -> KeyModelRotator:
    return get_rotator()


def _chat_with_retry(rotator: KeyModelRotator, preferred_model: str = AGENT_MODEL, **kwargs: Any) -> tuple[Any, str]:
    return rotator.chat_completion(preferred_model=preferred_model, fallback_models=AGENT_FALLBACK_MODELS, **kwargs)


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if "</thought>" in cleaned:
        cleaned = cleaned.split("</thought>", 1)[-1].strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return json.loads(cleaned)


def run_case_agent(
    store: DatasetStore,
    req: dict[str, Any],
    media_index: dict[str, Any],
    client: KeyModelRotator | None = None,
    save_trace: bool = True,
) -> dict[str, Any]:
    """Run the tool-calling agent + deterministic verifier/repair loop for one request."""
    client = client or _make_client()
    session = CaseToolSession(store, req, media_index=media_index)
    case_id = req["case_id"]

    q_lower = req["question"].lower()
    has_block_rules = (
        "no partial" in q_lower
        or "full-budget" in q_lower
        or "indivisible" in q_lower
        or any(
            m.get("ad_limit") and "signed" in m["ad_limit"].get("reason", "").lower()
            for m in session.bundle["ad_scope_metrics"]
        )
    )
    has_custom_rules = (
        has_block_rules
        or "prorated" in q_lower
        or "worst-case" in q_lower
        or "unresolved" in q_lower
        or (req["objective"] == "net_value" and req["outcome_value_usd"] is None)
    )

    # Compact performance summary (keep full ad_scope_metrics, omit redundant raw deliveries unless needed)
    perf_ev = session.get_performance_evidence()
    if len(perf_ev.get("deliveries", [])) == len(perf_ev.get("ad_scope_metrics", [])):
        # Slim down duplicated delivery metrics while preserving delivery_id & funnel
        perf_ev = {
            **perf_ev,
            "deliveries": [
                {
                    "delivery_id": d["delivery_id"],
                    "ad_id": d["ad_id"],
                    "scope_id": d["scope_id"],
                    "delivery_date": d["delivery_date"],
                    "impressions": d["impressions"],
                    "clicks": d["clicks"],
                    "interactions": d["interactions"],
                    "spend_usd": d["spend_usd"],
                    "funnel": d["funnel"],
                    "outcome_report_id": d["outcome"].get("report_id"),
                    "secondary_report_id": d["secondary"].get("report_id"),
                }
                for d in perf_ev["deliveries"]
            ],
        }

    # Deterministic initial evidence retrieval (avoids redundant round-trips while keeping tools callable)
    initial_evidence: dict[str, Any] = {
        "case_context": session.get_case_context(),
        "performance_evidence": perf_ev,
    }
    if has_block_rules and "prorated" not in q_lower:
        # Build discrete block list from active signed ad_limits (or full-budget prompt blocks)
        auto_blocks = []
        for m in session.bundle["ad_scope_metrics"]:
            if m["eligible"] != 1:
                continue
            lim = m.get("ad_limit")
            if lim and "signed" in lim.get("reason", "").lower():
                blk: dict[str, Any] = {
                    "ad_variant_id": m["ad_variant_id"],
                    "scope_id": m["scope"]["scope_id"],
                    "quoted_budget_usd": float(lim["max_spend_usd"]),
                }
                cm = re.search(r"Contribution is \$([0-9]+(?:\.[0-9]+)?)", lim["reason"])
                if cm:
                    blk["per_outcome_contribution_usd"] = float(cm.group(1))
                auto_blocks.append(blk)
        if auto_blocks:
            initial_evidence["block_solver"] = session.solve_and_check_allocation(
                mode="discrete_blocks", blocks=auto_blocks
            )
        else:
            initial_evidence["custom_rule_notice"] = (
                "Custom discrete-block / signed-contribution rules apply. Parse the per-unit contribution terms "
                "and effective date from question, then call solve_and_check_allocation."
            )
    elif has_custom_rules:
        initial_evidence["custom_rule_notice"] = (
            "Custom signed-contribution / worst-case cohort rules apply. Check effective dates against as_of "
            "and call solve_and_check_allocation with exact parameters."
        )
    else:
        initial_evidence["baseline_solver"] = session.solve_and_check_allocation(mode="standard")
    if session.bundle["ab_tests"]:
        initial_evidence["ab_tests"] = session.get_ab_tests()
    creative_triggers = (
        "video", "image", "photo", "copy", "cta", "opening", "timestamp",
        "language", "peer", "creative", "frame", "cup", "headline", "line",
        "sentence", "shot", "portion", "visual", "test", "a/b", "compare",
    )
    if session.bundle["video_segments"] or session.bundle["ab_tests"] or any(t in q_lower for t in creative_triggers):
        initial_evidence["creatives_and_segments"] = session.get_creatives_and_segments()

    for did in re.findall(r"delivery_\d+", req["question"]):
        initial_evidence.setdefault("delivery_details", {})[did] = session.get_delivery_detail(did)

    user_msg = (
        f"Solve this marketing allocation request:\n"
        f"{json.dumps(req, indent=2, ensure_ascii=False)}\n\n"
        "Pre-retrieved cutoff-enforced evidence:\n"
        f"{json.dumps(initial_evidence, ensure_ascii=False)}\n\n"
        "If `question` introduces custom block prices, minimum outcome floors, custom per-unit contributions/incentives, "
        "worst-case cohort checks, or proposed A/B test prices/deadlines not already solved in `baseline_solver`/`block_solver`, "
        "call `solve_and_check_allocation` with those exact parameters first. "
        "Otherwise, use the exact allocations from `baseline_solver` or `block_solver` and emit the final JSON plan directly."
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    llm_calls: list[dict[str, Any]] = []
    tool_events: list[dict[str, Any]] = []
    total_in_tokens = 0
    total_out_tokens = 0
    active_model = AGENT_MODEL

    def _record_usage(stage: str, resp: Any, used_model: str) -> None:
        nonlocal total_in_tokens, total_out_tokens, active_model
        active_model = used_model
        in_tok, out_tok = extract_usage_tokens(resp)
        total_in_tokens += in_tok
        total_out_tokens += out_tok
        llm_calls.append(
            {
                "stage": stage,
                "provider": LLM_PROVIDER,
                "model": used_model,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": round(estimate_cost_usd(used_model, in_tok, out_tok), 8),
            }
        )

    plan: dict[str, Any] | None = None
    for step in range(5):
        resp, used_mod = _chat_with_retry(
            client,
            preferred_model=active_model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.0,
        )
        _record_usage(f"agent_step_{step}", resp, used_mod)
        msg = resp.choices[0].message

        if msg.tool_calls:
            dumped = msg.model_dump(exclude_none=True)
            if "content" not in dumped:
                dumped["content"] = ""
            messages.append(dumped)
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    fn_args = {}
                result = session.dispatch(fn_name, fn_args)
                tool_events.append({"tool": fn_name, "args": fn_args})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
        else:
            messages.append({"role": "assistant", "content": msg.content or ""})
            try:
                plan = _extract_json_object(msg.content or "")
            except Exception as exc:
                plan = None
                messages.append(
                    {
                        "role": "user",
                        "content": f"Your output was not valid JSON ({exc}). Return ONLY a valid JSON object matching the schema.",
                    }
                )
                continue
            break

    if plan is None:
        resp, used_mod = _chat_with_retry(
            client,
            preferred_model=active_model,
            messages=messages + [{"role": "user", "content": "Output the final JSON object now."}],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        _record_usage("agent_force_json", resp, used_mod)
        raw_txt = resp.choices[0].message.content or "{}"
        messages.append({"role": "assistant", "content": raw_txt})
        plan = _extract_json_object(raw_txt)

    verifier_history: list[list[str]] = []
    for repair_idx in range(MAX_REPAIR_TURNS + 1):
        errs = verify_case_plan(
            plan,
            session.bundle,
            valid_source_ids=session.valid_source_ids,
            strict_dm_coverage=True,
        )
        verifier_history.append(errs)
        if not errs or repair_idx == MAX_REPAIR_TURNS:
            break

        repair_prompt = (
            "The deterministic verifier found the following errors in your JSON plan:\n"
            + "\n".join(f"- {e}" for e in errs)
            + "\n\nFix ONLY these issues using the exact retrieved tool values and return the complete corrected JSON object."
        )
        messages.append({"role": "user", "content": repair_prompt})
        resp, used_mod = _chat_with_retry(
            client,
            preferred_model=active_model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        _record_usage(f"agent_repair_{repair_idx + 1}", resp, used_mod)
        raw_txt = resp.choices[0].message.content or "{}"
        messages.append({"role": "assistant", "content": raw_txt})
        try:
            plan = _extract_json_object(raw_txt)
        except Exception:
            pass

    trace = {
        "case_id": case_id,
        "campaign_id": req["campaign_id"],
        "as_of": req["as_of"],
        "retrieved_tools": session.retrieved_tools,
        "tool_events": tool_events,
        "verifier_history": verifier_history,
        "final_errors": verifier_history[-1] if verifier_history else [],
        "llm_calls": llm_calls,
        "usage_summary": {
            "calls": len(llm_calls),
            "input_tokens": total_in_tokens,
            "output_tokens": total_out_tokens,
            "cost_usd": round(sum(c["cost_usd"] for c in llm_calls), 6),
        },
        "plan": plan,
    }

    if save_trace:
        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        (TRACES_DIR / f"{case_id}.json").write_text(
            json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return trace
