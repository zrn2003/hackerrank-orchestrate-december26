"""Deterministic output contract, constraint, and SQLite consistency verifier."""

from __future__ import annotations

import json
from typing import Any


def verify_case_plan(
    plan: dict[str, Any],
    bundle: dict[str, Any],
    valid_source_ids: set[str] | None = None,
    strict_dm_coverage: bool = True,
) -> list[str]:
    """Return a list of invariant/schema violations for a generated case plan (empty = PASS)."""
    errors: list[str] = []
    req = bundle["request"]
    budget = float(req["budget_usd"])

    required_fields = [
        "allocations_json",
        "unallocated_budget_usd",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
        "rationale",
    ]
    for field in required_fields:
        if field not in plan:
            errors.append(f"Missing required field: {field}")
    if errors:
        return errors

    # Validate list-of-object fields
    for list_field in [
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ]:
        val = plan[list_field]
        if not isinstance(val, list) or not all(isinstance(item, dict) for item in val):
            errors.append(f"{list_field} must be a JSON array of objects.")

    if not isinstance(plan["rationale"], str) or not plan["rationale"].strip():
        errors.append("rationale must be a non-empty string.")

    try:
        unalloc = float(plan["unallocated_budget_usd"])
    except (TypeError, ValueError):
        errors.append("unallocated_budget_usd must be numeric.")
        unalloc = -1.0

    if errors:
        return errors

    # Lookup maps from ground-truth bundle at as_of
    metrics_map = {
        (m["ad_variant_id"], m["scope"]["scope_id"]): m for m in bundle["ad_scope_metrics"]
    }
    scope_map = {s["scope_id"]: s for s in bundle["scopes"]}
    ads_map = bundle["ads"]

    # 1. Verify allocations & budget reconciliation
    total_alloc = 0.0
    scope_totals: dict[str, float] = {}
    seen_alloc_pairs: set[tuple[str, str]] = set()
    for al in plan["allocations_json"]:
        ad_id = al.get("ad_variant_id")
        sc_obj = al.get("scope")
        sc_id = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None
        amt = al.get("allocation_usd")

        if not ad_id or not sc_id or amt is None or set(al.keys()) != {"ad_variant_id", "scope", "allocation_usd"}:
            errors.append(f"Malformed or extra-key allocation entry (allowed keys: ad_variant_id, scope, allocation_usd): {al}")
            continue
        try:
            amt_f = float(amt)
        except (TypeError, ValueError):
            errors.append(f"Non-numeric allocation_usd in {al}")
            continue
        if amt_f <= 0:
            errors.append(f"Allocation amount must be positive (>0): {al}")
        total_alloc += amt_f
        scope_totals[sc_id] = scope_totals.get(sc_id, 0.0) + amt_f

        pair = (ad_id, sc_id)
        if pair in seen_alloc_pairs:
            errors.append(f"Duplicate allocation for {pair}")
        seen_alloc_pairs.add(pair)

        if sc_id not in scope_map or scope_map[sc_id]["eligible"] != 1:
            errors.append(f"Funded scope {sc_id} is missing or ineligible.")
        if ad_id in ads_map and ads_map[ad_id]["ad_source"] != "campaign":
            errors.append(f"Funded ad {ad_id} is a peer ad, not a campaign ad.")

        gt = metrics_map.get(pair)
        if gt:
            if amt_f > gt["effective_max_spend_usd"] + 1e-6:
                errors.append(
                    f"Allocation {amt_f} for {pair} exceeds effective cap {gt['effective_max_spend_usd']}."
                )
            if gt["primary"]["status"] != "confirmed":
                # Allow net_value cases whose per-unit contribution comes from ad_limits/prompt when outcomes are confirmed
                if not (
                    req["objective"] == "net_value"
                    and req["outcome_value_usd"] is None
                    and gt["qualifying_outcomes"] is not None
                ):
                    errors.append(f"Funded {pair} has non-confirmed primary status '{gt['primary']['status']}'.")
            if gt["secondary"]["status"] != "confirmed" or gt["secondary"]["meets_limit"] is not True:
                q_low = req["question"].lower()
                allow_wc = ("worst-case" in q_low or "unresolved" in q_low) and gt["secondary"]["status"] == "pending"
                if not allow_wc:
                    errors.append(
                        f"Funded {pair} does not have confirmed passing secondary metric (status={gt['secondary']['status']}, meets_limit={gt['secondary']['meets_limit']})."
                    )

    for sc_id, sc_sum in scope_totals.items():
        sc_cap = scope_map.get(sc_id, {}).get("max_spend_usd")
        if sc_cap is not None and sc_sum > float(sc_cap) + 1e-6:
            errors.append(f"Total allocation {sc_sum} in scope {sc_id} exceeds scope max_spend_usd {sc_cap}.")

    if unalloc < -1e-6:
        errors.append(f"unallocated_budget_usd cannot be negative ({unalloc}).")
    if abs((total_alloc + unalloc) - budget) > 0.02:
        errors.append(
            f"Budget reconciliation failed: allocations ({total_alloc}) + unallocated ({unalloc}) != budget ({budget})."
        )

    # 2. Verify decision_metrics_json against SQLite at as_of
    dm_pairs: set[tuple[str, str]] = set()
    for dm in plan["decision_metrics_json"]:
        ad_id = dm.get("ad_variant_id")
        sc_obj = dm.get("scope")
        sc_id = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None
        pair = (ad_id, sc_id)
        dm_pairs.add(pair)

        gt = metrics_map.get(pair)
        if not gt:
            errors.append(f"decision_metrics_json references unknown or out-of-case pair {pair}.")
            continue

        pri = dm.get("primary")
        sec = dm.get("secondary")
        if not isinstance(pri, dict) or not isinstance(sec, dict):
            errors.append(f"DM {pair} primary and secondary must be JSON objects.")
            continue
        if pri.get("status") != gt["primary"]["status"]:
            if not (
                req["objective"] == "net_value"
                and req["outcome_value_usd"] is None
                and gt["qualifying_outcomes"] is not None
                and pri.get("status") in {"confirmed", "projected", "unavailable"}
            ):
                errors.append(
                    f"DM {pair} primary status '{pri.get('status')}' != expected '{gt['primary']['status']}'."
                )
        elif gt["primary"]["status"] == "confirmed":
            # Note: allow net_value with custom prompt terms if primary name matches
            if pri.get("value") is None:
                errors.append(f"DM {pair} primary value is null despite confirmed status.")
            elif req["objective"] != "net_value":
                try:
                    if abs(float(pri["value"]) - float(gt["primary"]["value"])) > 0.05:
                        errors.append(
                            f"DM {pair} primary value {pri['value']} != expected {gt['primary']['value']}."
                        )
                except (TypeError, ValueError):
                    errors.append(f"DM {pair} primary value must be numeric, got {pri.get('value')!r}.")
        elif pri.get("value") is not None:
            errors.append(f"DM {pair} pending/unavailable primary value must be null, got {pri.get('value')}.")

        if sec.get("status") != gt["secondary"]["status"]:
            errors.append(
                f"DM {pair} secondary status '{sec.get('status')}' != expected '{gt['secondary']['status']}'."
            )
        elif gt["secondary"]["status"] == "confirmed":
            try:
                if sec.get("value") is None or abs(float(sec["value"]) - float(gt["secondary"]["value"])) > 0.05:
                    errors.append(
                        f"DM {pair} secondary value {sec.get('value')} != expected {gt['secondary']['value']}."
                    )
            except (TypeError, ValueError):
                errors.append(f"DM {pair} secondary value must be numeric, got {sec.get('value')!r}.")
            if sec.get("meets_limit") != gt["secondary"]["meets_limit"]:
                errors.append(
                    f"DM {pair} secondary meets_limit {sec.get('meets_limit')} != expected {gt['secondary']['meets_limit']}."
                )
        else:
            if sec.get("value") is not None or sec.get("meets_limit") is not None:
                errors.append(f"DM {pair} non-confirmed secondary value & meets_limit must be null.")

    if strict_dm_coverage:
        expected_eligible_pairs = {
            k for k, m in metrics_map.items() if m["eligible"] == 1
        }
        missing_dm = expected_eligible_pairs - dm_pairs
        if missing_dm:
            errors.append(f"decision_metrics_json missing eligible case pairs: {sorted(missing_dm)}")

    # 3. Verify comparisons_json structure
    valid_comp_ids = {ab["comparison_id"] for ab in bundle["ab_tests"]}
    for comp in plan["comparisons_json"]:
        st = comp.get("status")
        if st not in {"analyzed", "proposed"}:
            errors.append(f"Invalid comparison status '{st}'.")
        for list_k in ("arms", "varied", "held_fixed"):
            if not isinstance(comp.get(list_k), list) or not all(isinstance(x, str) for x in comp[list_k]):
                errors.append(f"Comparison field '{list_k}' must be a list of strings.")
        if st == "analyzed":
            cid = comp.get("comparison_id")
            if cid not in valid_comp_ids:
                errors.append(f"Analyzed comparison_id '{cid}' not found in case ab_tests by as_of.")
            if not comp.get("finding"):
                errors.append("Analyzed comparison missing 'finding'.")
        elif st == "proposed":
            if comp.get("comparison_id") is not None:
                errors.append("Proposed comparison must have comparison_id: null.")
            if not comp.get("decision_rule"):
                errors.append("Proposed comparison missing 'decision_rule'.")
            avail = comp.get("available_for_test_usd")
            est = comp.get("estimated_cost_usd")
            if avail is not None:
                try:
                    avail_f = float(avail)
                    if abs(avail_f - unalloc) > 0.02:
                        errors.append(
                            f"Proposed comparison available_for_test_usd ({avail}) must equal unallocated_budget_usd ({unalloc})."
                        )
                    if est is not None and comp.get("fits_budget") is not None:
                        exp_fit = avail_f >= float(est) - 1e-6
                        if bool(comp["fits_budget"]) != exp_fit:
                            errors.append(
                                "Proposed comparison fits_budget inconsistent with estimated_cost_usd vs available_for_test_usd."
                            )
                except (TypeError, ValueError):
                    errors.append(f"Non-numeric test cost/availability in comparison: {comp}")

    # 4. Verify evidence_refs_json source IDs if valid_source_ids supplied
    if valid_source_ids is not None:
        for ev in plan["evidence_refs_json"]:
            sid = ev.get("source_id")
            if not sid or sid not in valid_source_ids:
                errors.append(f"Cited source_id '{sid}' not in retrieved evidence for {req['case_id']} at as_of.")

    return errors
