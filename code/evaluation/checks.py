"""Programmatic Evidence, Reasoning, and Decision audits for the evaluator."""

from __future__ import annotations

import json
import re
from typing import Any

from data.db import DatasetStore
from verifier import verify_case_plan


def audit_case_programmatic(
    req: dict[str, Any],
    output_row: dict[str, Any],
    trace: dict[str, Any] | None,
    store: DatasetStore,
) -> dict[str, Any]:
    """Audit one case across Evidence, Reasoning, and Decision axes."""
    bundle = store.get_case_bundle(req)

    # Parse output row fields
    try:
        plan = {
            "allocations_json": json.loads(output_row["allocations_json"]),
            "unallocated_budget_usd": float(output_row["unallocated_budget_usd"]),
            "decision_metrics_json": json.loads(output_row["decision_metrics_json"]),
            "creative_recommendations_json": json.loads(output_row["creative_recommendations_json"]),
            "comparisons_json": json.loads(output_row["comparisons_json"]),
            "evidence_refs_json": json.loads(output_row["evidence_refs_json"]),
            "rationale": output_row["rationale"],
        }
    except Exception as exc:
        return {
            "case_id": req["case_id"],
            "evidence_ok": False,
            "reasoning_ok": False,
            "decision_ok": False,
            "issues": [f"JSON parse failure: {exc}"],
        }

    # Build valid source IDs at as_of (including peer deliveries)
    valid_sources: set[str] = {req["case_id"], req["campaign_id"]}
    if bundle["brief"].get("file"):
        valid_sources.add(bundle["brief"]["file"])
    for sc in bundle["scopes"]:
        valid_sources.add(sc["scope_id"])
    for ad_id in bundle["ads"]:
        valid_sources.add(ad_id)
    for d in bundle["deliveries"]:
        valid_sources.add(d["delivery_id"])
        if d["outcome"].get("report_id"):
            valid_sources.add(d["outcome"]["report_id"])
        if d["secondary"].get("report_id"):
            valid_sources.add(d["secondary"]["report_id"])
        for f in d["funnel"].values():
            if f.get("report_id"):
                valid_sources.add(f["report_id"])
        if d.get("ad_limit"):
            valid_sources.add(d["ad_limit"]["limit_id"])
    for lim in bundle["ad_limits_all"]:
        if lim.get("active"):
            valid_sources.add(lim["active"]["limit_id"])
    for ab in bundle["ab_tests"]:
        valid_sources.add(ab["comparison_id"])
        for arm_id in ab["arms"]:
            valid_sources.add(arm_id)
    for seg in bundle["video_segments"]:
        valid_sources.add(seg["segment_report_id"])
    for pd in bundle.get("peer_deliveries", []):
        valid_sources.add(pd["delivery_id"])
        if pd.get("scope"):
            valid_sources.add(pd["scope"]["scope_id"])
        for o in pd.get("outcomes", {}).values():
            if o.get("report_id"):
                valid_sources.add(o["report_id"])
        for s in pd.get("secondary", {}).values():
            if s.get("report_id"):
                valid_sources.add(s["report_id"])
    for did in re.findall(r"delivery_\d+", req["question"]):
        rec = store.get_delivery_record(did, req["as_of"])
        if rec:
            valid_sources.add(did)
            if rec.get("scope"):
                valid_sources.add(rec["scope"]["scope_id"])
            if rec.get("ad"):
                valid_sources.add(rec["ad"]["ad_id"])

    issues: list[str] = []

    # 1. Evidence checks
    evidence_ok = True
    if trace:
        tools = set(trace.get("retrieved_tools", []))
        if "get_case_context" not in tools or "get_performance_evidence" not in tools:
            evidence_ok = False
            issues.append("Evidence: missing required context/performance tool calls.")
        if bundle["ab_tests"] and "get_ab_tests" not in tools:
            evidence_ok = False
            issues.append("Evidence: case has completed ab_tests but get_ab_tests was not called.")
    if not plan["evidence_refs_json"]:
        evidence_ok = False
        issues.append("Evidence: evidence_refs_json is empty.")

    # 2. Run full verifier for reasoning & decision invariants
    ver_errs = verify_case_plan(plan, bundle, valid_source_ids=valid_sources, strict_dm_coverage=True)
    reasoning_ok = True
    decision_ok = True
    for err in ver_errs:
        issues.append(err)
        if any(k in err for k in ("source_id", "DM ", "decision_metrics_json")):
            if "source_id" in err:
                evidence_ok = False
            else:
                reasoning_ok = False
        elif any(k in err for k in ("Comparison", "comparison_id")):
            reasoning_ok = False
        else:
            decision_ok = False

    # 3. Check test cost consistency if proposed test has pricing fields
    for comp in plan["comparisons_json"]:
        if comp.get("status") == "proposed" and comp.get("estimated_cost_usd") is not None:
            avail = comp.get("available_for_test_usd")
            if avail is not None:
                try:
                    avail_f = float(avail)
                    est_f = float(comp["estimated_cost_usd"])
                    if abs(avail_f - float(plan["unallocated_budget_usd"])) > 0.02:
                        reasoning_ok = False
                        issues.append(
                            f"Reasoning: available_for_test_usd ({avail}) != unallocated_budget_usd ({plan['unallocated_budget_usd']})."
                        )
                    if comp.get("fits_budget") is not None:
                        exp_fit = avail_f >= est_f - 1e-6
                        if bool(comp["fits_budget"]) != exp_fit:
                            reasoning_ok = False
                            issues.append("Reasoning: fits_budget inconsistent with estimated_cost_usd vs available_for_test_usd.")
                except (TypeError, ValueError):
                    reasoning_ok = False
                    issues.append(f"Reasoning: non-numeric test pricing fields in {comp}.")

    return {
        "case_id": req["case_id"],
        "evidence_ok": evidence_ok,
        "reasoning_ok": reasoning_ok,
        "decision_ok": decision_ok,
        "issues": issues,
        "bundle": bundle,
        "plan": plan,
    }


def compare_against_samples(
    sample_reqs: list[dict[str, Any]],
    sample_outs: dict[str, dict[str, Any]],
    pred_rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare predicted sample outputs against dataset/sample_output.csv."""
    exact_alloc = 0
    exact_unalloc = 0
    dm_matches = 0
    dm_total = 0
    per_case: list[dict[str, Any]] = []

    for r in sample_reqs:
        cid = r["case_id"]
        gt = sample_outs[cid]
        pr = pred_rows.get(cid)
        if not pr:
            per_case.append({"case_id": cid, "status": "MISSING"})
            continue

        gt_alloc = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in json.loads(gt["allocations_json"])}
        pr_alloc = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in json.loads(pr["allocations_json"])}
        alloc_ok = gt_alloc == pr_alloc
        if alloc_ok:
            exact_alloc += 1

        unalloc_ok = abs(float(gt["unallocated_budget_usd"]) - float(pr["unallocated_budget_usd"])) <= 0.02
        if unalloc_ok:
            exact_unalloc += 1

        gt_dms = {(d["ad_variant_id"], d["scope"]["scope_id"]): d for d in json.loads(gt["decision_metrics_json"])}
        pr_dms = {(d["ad_variant_id"], d["scope"]["scope_id"]): d for d in json.loads(pr["decision_metrics_json"])}
        for k, gd in gt_dms.items():
            dm_total += 1
            pd = pr_dms.get(k)
            if (
                pd
                and pd["primary"]["status"] == gd["primary"]["status"]
                and pd["secondary"]["status"] == gd["secondary"]["status"]
                and pd["secondary"]["meets_limit"] == gd["secondary"]["meets_limit"]
            ):
                dm_matches += 1

        per_case.append(
            {
                "case_id": cid,
                "alloc_ok": alloc_ok,
                "unalloc_ok": unalloc_ok,
                "gt_alloc": gt_alloc,
                "pr_alloc": pr_alloc,
            }
        )

    return {
        "total": len(sample_reqs),
        "exact_alloc": exact_alloc,
        "exact_unalloc": exact_unalloc,
        "dm_matches": dm_matches,
        "dm_total": dm_total,
        "per_case": per_case,
    }
