"""Agent-callable tools and deterministic optimization/scenario calculators."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from typing import Any

from config import MEDIA_INDEX_PATH
from data.db import DatasetStore


class CaseToolSession:
    """Stateful per-case tool provider that tracks retrieved records and source IDs."""

    def __init__(self, store: DatasetStore, req: dict[str, Any], media_index: dict[str, Any] | None = None) -> None:
        self.store = store
        self.req = req
        self.bundle = store.get_case_bundle(req)
        self.media_index = media_index if media_index is not None else self._load_media_index()
        self.retrieved_tools: list[str] = []
        self.valid_source_ids: set[str] = {req["case_id"]}
        self._register_bundle_sources()

    @staticmethod
    def _load_media_index() -> dict[str, Any]:
        if MEDIA_INDEX_PATH.exists():
            return json.loads(MEDIA_INDEX_PATH.read_text(encoding="utf-8"))
        return {}

    def _register_bundle_sources(self) -> None:
        b = self.bundle
        if b["brief"].get("file"):
            self.valid_source_ids.add(b["brief"]["file"])
        self.valid_source_ids.add(b["request"]["campaign_id"])
        for sc in b["scopes"]:
            self.valid_source_ids.add(sc["scope_id"])
        for ad_id in b["ads"]:
            self.valid_source_ids.add(ad_id)
        for d in b["deliveries"]:
            self.valid_source_ids.add(d["delivery_id"])
            if d["outcome"].get("report_id"):
                self.valid_source_ids.add(d["outcome"]["report_id"])
            if d["secondary"].get("report_id"):
                self.valid_source_ids.add(d["secondary"]["report_id"])
            for f in d["funnel"].values():
                if f.get("report_id"):
                    self.valid_source_ids.add(f["report_id"])
            if d.get("ad_limit"):
                self.valid_source_ids.add(d["ad_limit"]["limit_id"])
        for lim_entry in b["ad_limits_all"]:
            if lim_entry.get("active"):
                self.valid_source_ids.add(lim_entry["active"]["limit_id"])
        for ab in b["ab_tests"]:
            self.valid_source_ids.add(ab["comparison_id"])
            for arm_id in ab["arms"]:
                self.valid_source_ids.add(arm_id)
        for seg in b["video_segments"]:
            self.valid_source_ids.add(seg["segment_report_id"])
        for pd in b.get("peer_deliveries", []):
            self.valid_source_ids.add(pd["delivery_id"])
            if pd.get("scope"):
                self.valid_source_ids.add(pd["scope"]["scope_id"])
            for o in pd.get("outcomes", {}).values():
                if o.get("report_id"):
                    self.valid_source_ids.add(o["report_id"])
            for s in pd.get("secondary", {}).values():
                if s.get("report_id"):
                    self.valid_source_ids.add(s["report_id"])

    def get_case_context(self) -> dict[str, Any]:
        """Return request constraints, campaign brief, scopes (eligible vs ineligible), and active/upcoming ad_limits."""
        self.retrieved_tools.append("get_case_context")
        b = self.bundle
        return {
            "request": b["request"],
            "brief": b["brief"],
            "scopes": b["scopes"],
            "ad_limits": b["ad_limits_all"],
        }

    def get_performance_evidence(self) -> dict[str, Any]:
        """Return cutoff-enforced metrics per (ad_variant_id, scope_id) and per delivery_id, plus funnel snapshots."""
        self.retrieved_tools.append("get_performance_evidence")
        b = self.bundle
        return {
            "as_of": self.req["as_of"],
            "objective": self.req["objective"],
            "secondary_rule": {
                "metric": self.req["secondary_metric"],
                "operator": self.req["secondary_operator"],
                "limit_pct": self.req["secondary_limit_pct"],
            },
            "ad_scope_metrics": b["ad_scope_metrics"],
            "deliveries": b["deliveries"],
        }

    def get_ab_tests(self) -> dict[str, Any]:
        """Return completed A/B comparisons available by as_of with arm-level pooled metrics."""
        self.retrieved_tools.append("get_ab_tests")
        return {
            "as_of": self.req["as_of"],
            "comparisons": self.bundle["ab_tests"],
        }

    def get_creatives_and_segments(self) -> dict[str, Any]:
        """Return campaign and peer ads with copy, CTA, cached VLM/whisper media analysis, and video segment metrics."""
        self.retrieved_tools.append("get_creatives_and_segments")
        enriched_ads: dict[str, Any] = {}
        for ad_id, ad in self.bundle["ads"].items():
            mpath = ad.get("media_path", "")
            media_info = self.media_index.get(mpath)
            enriched_ads[ad_id] = {
                **ad,
                "media_analysis": media_info.get("analysis") if media_info else None,
            }
        return {
            "ads": enriched_ads,
            "peer_deliveries": self.bundle.get("peer_deliveries", []),
            "video_segments": self.bundle["video_segments"],
        }

    def get_delivery_detail(self, delivery_id: str) -> dict[str, Any]:
        """Inspect any specific delivery (e.g., peer benchmark delivery) as of as_of."""
        self.retrieved_tools.append(f"get_delivery_detail:{delivery_id}")
        rec = self.store.get_delivery_record(
            delivery_id=delivery_id,
            as_of=self.req["as_of"],
            objective=self.req["objective"],
            secondary_operator=self.req["secondary_operator"],
            secondary_limit_pct=self.req["secondary_limit_pct"],
            outcome_value_usd=self.req["outcome_value_usd"],
            incentive_cost_usd=self.req["incentive_cost_usd"],
        )
        if rec is None:
            return {"error": f"Delivery {delivery_id} not found."}

        # Register retrieved source IDs for verification
        self.valid_source_ids.add(delivery_id)
        if rec.get("scope"):
            self.valid_source_ids.add(rec["scope"]["scope_id"])
        if rec.get("ad"):
            self.valid_source_ids.add(rec["ad"]["ad_id"])
            mpath = rec["ad"].get("media_path", "")
            if mpath in self.media_index:
                rec["ad"]["media_analysis"] = self.media_index[mpath].get("analysis")
        for snap in list(rec.get("funnel_snapshots", {}).values()) + list(rec.get("outcome_snapshots", {}).values()):
            if snap and snap.get("report_id"):
                self.valid_source_ids.add(snap["report_id"])
        if rec.get("target_secondary") and rec["target_secondary"].get("report_id"):
            self.valid_source_ids.add(rec["target_secondary"]["report_id"])
        for seg in rec.get("video_segments", []):
            self.valid_source_ids.add(seg["segment_report_id"])
        return rec

    def solve_and_check_allocation(
        self,
        mode: str = "standard",
        min_confirmed_outcomes: int = 1,
        custom_unit_values: dict[str, float] | None = None,
        incentive_cost_usd: float | None = None,
        blocks: list[dict[str, Any]] | None = None,
        fixed_options: list[dict[str, Any]] | None = None,
        worst_case_checks: list[dict[str, Any]] | None = None,
        proposed_test: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Deterministic budget allocator, discrete block evaluator, fixed bundle selector, cohort worst-case check, and test feasibility calculator."""
        self.retrieved_tools.append(f"solve_and_check_allocation:{mode}")
        req = self.req
        budget = float(req["budget_usd"])
        objective = req["objective"]
        sec_op = req["secondary_operator"]
        sec_lim = float(req["secondary_limit_pct"])

        out: dict[str, Any] = {"mode": mode, "budget_usd": budget}

        if mode == "fixed_options" and fixed_options:
            scope_map = {s["scope_id"]: s for s in self.bundle["scopes"]}
            evaluated = []
            for opt in fixed_options:
                legs = opt.get("legs", [])
                tot_cost = sum(float(l["allocation_usd"]) for l in legs)
                tot_out = int(opt.get("projected_outcomes", 0))
                sec_num = float(opt.get("secondary_numerator", 0))
                sec_den = float(opt.get("secondary_denominator", 0))
                comb_rate = round(100.0 * sec_num / sec_den, 2) if sec_den > 0 else None
                per_mkt_limit = opt.get("per_market_limit_pct")
                ok = tot_cost <= budget + 1e-6 and comb_rate is not None and (
                    comb_rate <= sec_lim if sec_op == "<=" else comb_rate >= sec_lim
                )
                for l in legs:
                    sc = scope_map.get(l["scope_id"], {})
                    if sc.get("eligible") != 1:
                        ok = False
                    if sc.get("max_spend_usd") is not None and float(l["allocation_usd"]) > float(sc["max_spend_usd"]) + 1e-6:
                        ok = False
                    if per_mkt_limit is not None and l.get("secondary_denominator"):
                        lr = 100.0 * float(l.get("secondary_numerator", 0)) / float(l["secondary_denominator"])
                        if (lr > float(per_mkt_limit) + 1e-6) if sec_op == "<=" else (lr < float(per_mkt_limit) - 1e-6):
                            ok = False
                evaluated.append({
                    "name": opt.get("name", "option"),
                    "total_cost_usd": tot_cost,
                    "projected_outcomes": tot_out,
                    "combined_secondary_pct": comb_rate,
                    "eligible": ok,
                    "legs": legs,
                })
            valid = [e for e in evaluated if e["eligible"]]
            allocs = []
            if valid:
                best = max(valid, key=lambda x: (x["projected_outcomes"], -x["total_cost_usd"]))
                allocs = [
                    {
                        "ad_variant_id": l["ad_variant_id"],
                        "scope": {"scope_id": l["scope_id"]},
                        "allocation_usd": round(float(l["allocation_usd"]), 2),
                    }
                    for l in best["legs"]
                ]
            spent = round(sum(a["allocation_usd"] for a in allocs), 2)
            out["evaluated_options"] = evaluated
            out["allocations_json"] = allocs
            out["unallocated_budget_usd"] = round(budget - spent, 2)

        elif mode == "discrete_blocks" and blocks:
            # Evaluate all-or-nothing block quotes
            evaluated_blocks = []
            for blk in blocks:
                ad_id = blk["ad_variant_id"]
                sc_id = blk["scope_id"]
                quoted = float(blk["quoted_budget_usd"])
                # Find matching metric row
                match = next(
                    (
                        m
                        for m in self.bundle["ad_scope_metrics"]
                        if m["ad_variant_id"] == ad_id and m["scope"]["scope_id"] == sc_id
                    ),
                    None,
                )
                if not match or match["eligible"] != 1:
                    evaluated_blocks.append({**blk, "eligible_to_book": False, "reason": "Ineligible or missing scope."})
                    continue
                if quoted > budget + 1e-6 or quoted > match["effective_max_spend_usd"] + 1e-6:
                    evaluated_blocks.append({**blk, "eligible_to_book": False, "reason": "Exceeds budget or cap."})
                    continue
                if match["secondary"]["status"] != "confirmed" or not match["secondary"]["meets_limit"]:
                    evaluated_blocks.append({**blk, "eligible_to_book": False, "reason": "Secondary not confirmed or fails limit."})
                    continue
                if match["qualifying_outcomes"] is None or match["spend_usd"] <= 0:
                    evaluated_blocks.append({**blk, "eligible_to_book": False, "reason": "Historical outcomes unavailable."})
                    continue

                proj_outcomes = math.floor((quoted / match["spend_usd"]) * match["qualifying_outcomes"])
                contrib = blk.get("per_outcome_contribution_usd")
                if contrib is None and custom_unit_values and ad_id in custom_unit_values:
                    contrib = custom_unit_values[ad_id]
                if contrib is None:
                    contrib = req["outcome_value_usd"]
                inc = incentive_cost_usd if incentive_cost_usd is not None else (req["incentive_cost_usd"] or 0.0)

                net_val = None
                if contrib is not None:
                    net_val = round(proj_outcomes * (float(contrib) - float(inc)) - quoted, 2)

                evaluated_blocks.append(
                    {
                        "ad_variant_id": ad_id,
                        "scope_id": sc_id,
                        "quoted_budget_usd": quoted,
                        "projected_outcomes": proj_outcomes,
                        "projected_net_value_usd": net_val,
                        "eligible_to_book": True if (net_val is None or net_val > 0) else False,
                    }
                )

            valid_blocks = [b for b in evaluated_blocks if b.get("eligible_to_book")]
            allocs = []
            if valid_blocks:
                if objective == "net_value":
                    best = max(valid_blocks, key=lambda x: (x["projected_net_value_usd"] or -1e9, x["projected_outcomes"]))
                else:
                    best = max(valid_blocks, key=lambda x: (x["projected_outcomes"], -x["quoted_budget_usd"]))
                allocs.append(
                    {
                        "ad_variant_id": best["ad_variant_id"],
                        "scope": {"scope_id": best["scope_id"]},
                        "allocation_usd": round(best["quoted_budget_usd"], 2),
                    }
                )
            spent = round(sum(a["allocation_usd"] for a in allocs), 2)
            out["evaluated_blocks"] = evaluated_blocks
            out["allocations_json"] = allocs
            out["unallocated_budget_usd"] = round(budget - spent, 2)

        else:
            # Standard greedy allocation across eligible, confirmed, limit-passing (ad, scope) options
            # Note: one best ad per scope (or multiple if caps allow? Check if multiple ads in same scope ever funded)
            wc_map: dict[tuple[str, str], bool] = {}
            if worst_case_checks:
                wc_results = []
                for wc in worst_case_checks:
                    num = int(wc["adjudicated_failures"])
                    unres = int(wc["unresolved_count"])
                    den = int(wc["denominator"])
                    best_pct = round(100.0 * num / den, 2) if den else None
                    worst_pct = round(100.0 * (num + unres) / den, 2) if den else None
                    max_allowed_total = math.floor(sec_lim * den / 100.0 + 1e-9)
                    max_tolerable_add = max(0, max_allowed_total - num)
                    passes_wc = (
                        (worst_pct <= sec_lim if sec_op == "<=" else best_pct >= sec_lim)
                        if worst_pct is not None
                        else False
                    )
                    wc_map[(wc["ad_variant_id"], wc["scope_id"])] = passes_wc
                    wc_results.append(
                        {
                            **wc,
                            "best_case_pct": best_pct,
                            "worst_case_pct": worst_pct,
                            "max_tolerable_additional": max_tolerable_add,
                            "passes_worst_case": passes_wc,
                        }
                    )
                out["worst_case_results"] = wc_results

            candidates = []
            for m in self.bundle["ad_scope_metrics"]:
                ad_id = m["ad_variant_id"]
                sc_id = m["scope"]["scope_id"]
                if m["eligible"] != 1 or m["effective_max_spend_usd"] <= 0:
                    continue
                if m["primary"]["status"] != "confirmed":
                    continue
                if (m["qualifying_outcomes"] or 0) < min_confirmed_outcomes:
                    continue

                if (ad_id, sc_id) in wc_map:
                    if not wc_map[(ad_id, sc_id)]:
                        continue
                else:
                    if m["secondary"]["status"] != "confirmed" or not m["secondary"]["meets_limit"]:
                        continue

                # Rank score: higher is better
                if objective == "cost_per_outcome":
                    score = -float(m["primary"]["value"])
                elif objective == "max_confirmed_outcomes":
                    # Outcomes per dollar spent
                    score = (m["qualifying_outcomes"] / m["spend_usd"]) if m["spend_usd"] > 0 else 0.0
                elif objective == "net_value":
                    unit_val = (
                        custom_unit_values[ad_id]
                        if (custom_unit_values and ad_id in custom_unit_values)
                        else req["outcome_value_usd"]
                    )
                    inc = incentive_cost_usd if incentive_cost_usd is not None else (req["incentive_cost_usd"] or 0.0)
                    if unit_val is not None and m["spend_usd"] > 0:
                        nv = m["qualifying_outcomes"] * (float(unit_val) - float(inc)) - m["spend_usd"]
                        if nv <= 0:
                            continue
                        score = nv / m["spend_usd"]
                    else:
                        score = (m["primary"]["value"] / m["spend_usd"]) if m["spend_usd"] > 0 else 0.0
                else:
                    score = 0.0

                candidates.append((score, m))

            # Rank all eligible passing (ad, scope) candidates and fill up to remaining budget & scope cap
            ranked = sorted(candidates, key=lambda x: x[0], reverse=True)
            scope_rem: dict[str, float] = {
                s["scope_id"]: float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else budget
                for s in self.bundle["scopes"]
            }
            remaining = budget
            allocs = []
            for _, m in ranked:
                if remaining <= 0:
                    break
                sc_id = m["scope"]["scope_id"]
                sc_left = scope_rem.get(sc_id, remaining)
                ad_lim = m["ad_limit"]["max_spend_usd"] if m.get("ad_limit") and m["ad_limit"]["max_spend_usd"] is not None else remaining
                if m.get("ad_limit") and m["ad_limit"].get("remaining_capacity") == 0:
                    ad_lim = 0.0
                cap = min(remaining, sc_left, float(ad_lim))
                amt = round(cap, 2)
                if amt > 0:
                    # Clean integer formatting when exact integer
                    if abs(amt - round(amt)) < 1e-6:
                        amt = int(round(amt))
                    allocs.append(
                        {
                            "ad_variant_id": m["ad_variant_id"],
                            "scope": {"scope_id": sc_id},
                            "allocation_usd": amt,
                        }
                    )
                    remaining = round(remaining - amt, 2)
                    scope_rem[sc_id] = round(sc_left - amt, 2)

            if abs(remaining - round(remaining)) < 1e-6:
                remaining = int(round(remaining))
            out["allocations_json"] = allocs
            out["unallocated_budget_usd"] = remaining

        if proposed_test:
            est_cost = round(
                float(proposed_test.get("arm_a_cost_usd", 0.0))
                + float(proposed_test.get("arm_b_cost_usd", 0.0))
                + float(proposed_test.get("one_time_fee_usd", 0.0)),
                2,
            )
            avail = out["unallocated_budget_usd"]
            test_res: dict[str, Any] = {
                "estimated_cost_usd": int(est_cost) if abs(est_cost - round(est_cost)) < 1e-6 else est_cost,
                "available_for_test_usd": avail,
                "fits_budget": avail >= est_cost - 1e-6,
            }
            if proposed_test.get("result_needed_by"):
                as_of_dt = datetime.strptime(req["as_of"], "%Y-%m-%d").date()
                need_dt = datetime.strptime(proposed_test["result_needed_by"], "%Y-%m-%d").date()
                total_days = int(proposed_test.get("delivery_days", 0)) + int(
                    proposed_test.get("reporting_lag_days", 0)
                )
                settle_dt = as_of_dt + timedelta(days=total_days)
                test_res["projected_settle_date"] = settle_dt.isoformat()
                test_res["fits_deadline"] = settle_dt <= need_dt
            out["proposed_test_feasibility"] = test_res

        return out

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "get_case_context":
            return self.get_case_context()
        if name == "get_performance_evidence":
            return self.get_performance_evidence()
        if name == "get_ab_tests":
            return self.get_ab_tests()
        if name == "get_creatives_and_segments":
            return self.get_creatives_and_segments()
        if name == "get_delivery_detail":
            return self.get_delivery_detail(args["delivery_id"])
        if name == "solve_and_check_allocation":
            return self.solve_and_check_allocation(**args)
        return {"error": f"Unknown tool: {name}"}


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_case_context",
            "description": "Retrieve the request details, campaign brief, eligible/ineligible scopes, and active/upcoming ad limits as of as_of.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_performance_evidence",
            "description": "Retrieve cutoff-gated primary and secondary metrics, funnel snapshots, spend, outcomes, and source IDs for all deliveries in the case.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ab_tests",
            "description": "Retrieve completed A/B comparisons available by as_of with arm-level and pooled metrics, varied elements, and held-fixed attributes.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_creatives_and_segments",
            "description": "Retrieve campaign and peer ads (copy, CTA, cached VLM visual/video breakdown) plus video_segment_metrics.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_delivery_detail",
            "description": "Inspect a specific historical or peer delivery_id (e.g. delivery_1977) as of as_of.",
            "parameters": {
                "type": "object",
                "properties": {"delivery_id": {"type": "string"}},
                "required": ["delivery_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve_and_check_allocation",
            "description": "Deterministically compute optimal allocations, unallocated budget, discrete block projections, worst-case cohort bounds, and proposed A/B test budget/deadline feasibility.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["standard", "discrete_blocks", "fixed_options"]},
                    "min_confirmed_outcomes": {"type": "integer"},
                    "custom_unit_values": {"type": "object", "additionalProperties": {"type": "number"}},
                    "incentive_cost_usd": {"type": "number"},
                    "fixed_options": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "projected_outcomes": {"type": "integer"},
                                "secondary_numerator": {"type": "number"},
                                "secondary_denominator": {"type": "number"},
                                "per_market_limit_pct": {"type": "number"},
                                "legs": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "ad_variant_id": {"type": "string"},
                                            "scope_id": {"type": "string"},
                                            "allocation_usd": {"type": "number"},
                                            "secondary_numerator": {"type": "number"},
                                            "secondary_denominator": {"type": "number"},
                                        },
                                        "required": ["ad_variant_id", "scope_id", "allocation_usd"],
                                    },
                                },
                            },
                            "required": ["legs", "projected_outcomes", "secondary_numerator", "secondary_denominator"],
                        },
                    },
                    "blocks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ad_variant_id": {"type": "string"},
                                "scope_id": {"type": "string"},
                                "quoted_budget_usd": {"type": "number"},
                                "per_outcome_contribution_usd": {"type": "number"},
                            },
                            "required": ["ad_variant_id", "scope_id", "quoted_budget_usd"],
                        },
                    },
                    "worst_case_checks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ad_variant_id": {"type": "string"},
                                "scope_id": {"type": "string"},
                                "adjudicated_failures": {"type": "integer"},
                                "unresolved_count": {"type": "integer"},
                                "denominator": {"type": "integer"},
                            },
                            "required": ["ad_variant_id", "scope_id", "adjudicated_failures", "unresolved_count", "denominator"],
                        },
                    },
                    "proposed_test": {
                        "type": "object",
                        "properties": {
                            "arm_a_cost_usd": {"type": "number"},
                            "arm_b_cost_usd": {"type": "number"},
                            "one_time_fee_usd": {"type": "number"},
                            "delivery_days": {"type": "integer"},
                            "reporting_lag_days": {"type": "integer"},
                            "result_needed_by": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
]
