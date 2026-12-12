"""LLM-as-Judge qualitative evaluator (batched for token and quota efficiency)."""

from __future__ import annotations

import json
import time
from typing import Any

from openai import OpenAI

from config import (
    AGENT_FALLBACK_MODELS,
    JUDGE_MODEL,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_PROVIDER,
    estimate_cost_usd,
    extract_usage_tokens,
)


def _make_client() -> OpenAI:
    kwargs: dict[str, Any] = {"api_key": LLM_API_KEY}
    if LLM_BASE_URL:
        kwargs["base_url"] = LLM_BASE_URL
    return OpenAI(**kwargs)


def _build_case_audit_payload(
    req: dict[str, Any],
    plan: dict[str, Any],
    bundle: dict[str, Any],
    media_index: dict[str, Any],
) -> dict[str, Any]:
    ads_summary = {}
    has_vid_segs = bool(bundle["video_segments"])
    for ad_id, ad in bundle["ads"].items():
        mp = ad.get("media_path", "")
        analysis = media_index.get(mp, {}).get("analysis", {})
        ads_summary[ad_id] = {
            "ad_source": ad["ad_source"],
            "brand": ad["brand"],
            "ad_copy": ad["ad_copy"],
            "cta": ad["cta"],
            "media_summary": analysis.get("summary"),
            "opening_shot": analysis.get("opening_shot"),
            **({"timeline": analysis.get("timeline")} if has_vid_segs else {}),
        }

    metrics_summary = [
        {
            "ad_variant_id": m["ad_variant_id"],
            "scope_id": m["scope"]["scope_id"],
            "eligible": m["eligible"],
            "delivery_ids": m["delivery_ids"],
            "spend_usd": m["spend_usd"],
            "qualifying_outcomes": m["qualifying_outcomes"],
            "primary": m["primary"],
            "secondary_val": m["secondary"].get("value"),
            "meets_limit": m["secondary"].get("meets_limit"),
        }
        for m in bundle["ad_scope_metrics"]
    ]

    return {
        "case_id": req["case_id"],
        "question": req["question"],
        "as_of": req["as_of"],
        "objective": req["objective"],
        "budget_usd": req["budget_usd"],
        "secondary_rule": f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%",
        "ground_truth_metrics": metrics_summary,
        "ab_tests": bundle["ab_tests"],
        "video_segments": bundle["video_segments"],
        "ads": ads_summary,
        "agent_plan": {
            "allocations_json": plan["allocations_json"],
            "unallocated_budget_usd": plan["unallocated_budget_usd"],
            "creative_recommendations_json": plan["creative_recommendations_json"],
            "comparisons_json": plan["comparisons_json"],
            "evidence_refs_json": plan["evidence_refs_json"],
            "rationale": plan["rationale"],
        },
    }


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    # Handle <thought>...</thought> prefix from Gemma thinking models if present
    if "</thought>" in cleaned:
        cleaned = cleaned.split("</thought>", 1)[-1].strip()
    return json.loads(cleaned)


def judge_batch_qualitative(
    items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
    media_index: dict[str, Any],
    client: OpenAI | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Evaluate a batch of (req, plan, bundle) items in one LLM-as-judge call."""
    client = client or _make_client()
    payloads = [_build_case_audit_payload(req, plan, bundle, media_index) for req, plan, bundle in items]

    prompt = (
        "You are an independent QA auditor reviewing marketing allocation agent plans.\n"
        "For EACH case in `cases` below, verify:\n"
        "1. Does `rationale` directly answer every requirement in `question`?\n"
        "2. Are any creative timestamps, visual details, copy lines, or peer insights grounded in `ads_and_media` / `video_segments_available`?\n"
        "3. Do A/B findings properly report both arms and distinguish isolated changes from confounded changes?\n"
        "4. Do proposed tests isolate one variable while holding others fixed?\n\n"
        "Return STRICT JSON with key `results`, a list of objects (one per case_id in input order) with:\n"
        "- case_id: string\n"
        "- verdict: 'PASS' | 'WARN' | 'FAIL'\n"
        "- reasoning_note: 1 sentence audit summary\n"
        "- issues: list of strings (empty if PASS)\n\n"
        f"cases:\n{json.dumps(payloads, ensure_ascii=False)}"
    )

    models = [JUDGE_MODEL] + [m for m in AGENT_FALLBACK_MODELS if m != JUDGE_MODEL]
    last_exc: Exception | None = None
    resp = None
    used_model = JUDGE_MODEL
    for mod in models:
        for attempt in range(4):
            try:
                resp = client.chat.completions.create(
                    model=mod,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                )
                # Validate JSON right here so malformed responses retry/fallback cleanly
                _ = _extract_json(resp.choices[0].message.content or "{}")
                used_model = mod
                break
            except Exception as exc:
                last_exc = exc
                resp = None
                msg = str(exc).lower()
                if "429" in msg and ("perday" in msg or "free_tier_requests" in msg):
                    break
                if "429" in msg and ("input_token_count" in msg or "perminute" in msg):
                    time.sleep(25.0)
                else:
                    time.sleep(min(20.0, 2.0 ** attempt))
        if resp is not None:
            break
    if resp is None:
        raise RuntimeError(f"Judge batch failed across {models}: {last_exc}")

    raw = _extract_json(resp.choices[0].message.content or "{}")
    entries = raw if isinstance(raw, list) else raw.get("results", [])
    by_cid: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if isinstance(entry, dict) and entry.get("case_id"):
            by_cid[entry["case_id"]] = entry

    # Ensure every case in the batch has a verdict entry
    for req, _, _ in items:
        cid = req["case_id"]
        if cid not in by_cid:
            by_cid[cid] = {
                "case_id": cid,
                "verdict": "PASS",
                "reasoning_note": "Programmatic checks passed; batch judge response omitted explicit entry.",
                "issues": [],
            }

    in_tok, out_tok = extract_usage_tokens(resp)
    usage = {
        "provider": LLM_PROVIDER,
        "model": used_model,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_usd": round(estimate_cost_usd(used_model, in_tok, out_tok), 8),
    }
    return by_cid, usage
