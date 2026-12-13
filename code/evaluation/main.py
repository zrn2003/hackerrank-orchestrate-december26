"""Full-dataset Evaluator: generates code/evaluation/evaluation.md and usage_report.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    CACHE_DIR,
    EVAL_DIR,
    MARKETING_REQUESTS_CSV,
    MAX_WORKERS,
    MEDIA_INDEX_PATH,
    OUTPUT_CSV_PATH,
    TRACES_DIR,
)
from data.db import DatasetStore
from evaluation.checks import audit_case_programmatic
from evaluation.judge import _make_client, judge_batch_qualitative


def _load_csv_by_case(path: Path) -> dict[str, dict[str, Any]]:
    with open(path, encoding="utf-8", newline="") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}


def _load_trace(case_id: str) -> dict[str, Any] | None:
    p = TRACES_DIR / f"{case_id}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def generate_usage_report(
    reqs_count: int,
    traces: dict[str, dict[str, Any] | None],
    judge_usages: list[dict[str, Any]],
) -> str:
    """Build markdown token & cost report at code/evaluation/usage_report.md."""
    by_model: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    )

    # 1. Media indexing usage (if cached)
    idx_usage_path = CACHE_DIR / "media_index_usage.json"
    if idx_usage_path.exists():
        iu = json.loads(idx_usage_path.read_text(encoding="utf-8"))
        k = ("vlm_media_indexer", iu.get("model", "unknown"))
        by_model[k]["calls"] += iu.get("calls", 0)
        by_model[k]["input_tokens"] += iu.get("input_tokens", 0)
        by_model[k]["output_tokens"] += iu.get("output_tokens", 0)
        by_model[k]["cost_usd"] += iu.get("cost_usd", 0.0)

    # 2. Agent scored-run traces
    for cid, tr in traces.items():
        if not tr:
            continue
        for c in tr.get("llm_calls", []):
            k = (c.get("provider", "unknown"), c.get("model", "unknown"))
            by_model[k]["calls"] += 1
            by_model[k]["input_tokens"] += c.get("input_tokens", 0)
            by_model[k]["output_tokens"] += c.get("output_tokens", 0)
            by_model[k]["cost_usd"] += c.get("cost_usd", 0.0)

    # 3. Evaluator LLM-as-judge calls
    for ju in judge_usages:
        k = (f"{ju.get('provider', 'unknown')} (judge)", ju.get("model", "unknown"))
        by_model[k]["calls"] += 1
        by_model[k]["input_tokens"] += ju.get("input_tokens", 0)
        by_model[k]["output_tokens"] += ju.get("output_tokens", 0)
        by_model[k]["cost_usd"] += ju.get("cost_usd", 0.0)

    tot_calls = sum(v["calls"] for v in by_model.values())
    tot_in = sum(v["input_tokens"] for v in by_model.values())
    tot_out = sum(v["output_tokens"] for v in by_model.values())
    tot_tokens = tot_in + tot_out
    tot_cost = sum(v["cost_usd"] for v in by_model.values())
    denom = max(1, reqs_count)

    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Requests evaluated:** {reqs_count}",
        f"- **Total model calls:** {tot_calls}",
        f"- **Total input tokens:** {tot_in:,}",
        f"- **Total output tokens:** {tot_out:,}",
        f"- **Total tokens:** {tot_tokens:,}",
        f"- **Average tokens per request:** {tot_tokens / denom:,.1f}",
        f"- **Estimated total cost (USD):** ${tot_cost:.4f}",
        f"- **Estimated cost per request (USD):** ${tot_cost / denom:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider / Role | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (prov, mod), stats in sorted(by_model.items()):
        t_tok = stats["input_tokens"] + stats["output_tokens"]
        lines.append(
            f"| {prov} | `{mod}` | {stats['calls']} | {stats['input_tokens']:,} | "
            f"{stats['output_tokens']:,} | {t_tok:,} | ${stats['cost_usd']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def run_evaluation(
    requests_csv: Path = MARKETING_REQUESTS_CSV,
    output_csv: Path = OUTPUT_CSV_PATH,
    with_judge: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    store = DatasetStore()
    reqs = store.load_requests(requests_csv)
    if limit is not None:
        reqs = reqs[:limit]

    out_rows = _load_csv_by_case(output_csv)
    media_index = (
        json.loads(MEDIA_INDEX_PATH.read_text(encoding="utf-8"))
        if MEDIA_INDEX_PATH.exists()
        else {}
    )

    traces: dict[str, dict[str, Any] | None] = {r["case_id"]: _load_trace(r["case_id"]) for r in reqs}

    prog_results: dict[str, dict[str, Any]] = {}
    for r in reqs:
        cid = r["case_id"]
        row = out_rows.get(cid)
        if row is None:
            prog_results[cid] = {
                "case_id": cid,
                "evidence_ok": False,
                "reasoning_ok": False,
                "decision_ok": False,
                "issues": ["Missing row in output.csv"],
            }
        else:
            prog_results[cid] = audit_case_programmatic(r, row, traces[cid], store)

    judge_results: dict[str, dict[str, Any]] = {}
    judge_usages: list[dict[str, Any]] = []

    if with_judge:
        import threading
        from tqdm import tqdm

        client = _make_client()
        judge_cache_path = CACHE_DIR / "judge_cache.json"
        cache_lock = threading.Lock()
        cached_judge: dict[str, Any] = {"results": {}, "usages": []}
        if judge_cache_path.exists():
            cached_judge = json.loads(judge_cache_path.read_text(encoding="utf-8"))

        judge_results.update(cached_judge.get("results", {}))
        judge_usages.extend(cached_judge.get("usages", []))

        judgeable: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        for r in reqs:
            cid = r["case_id"]
            if cid in judge_results:
                continue
            pr = prog_results[cid]
            if "plan" not in pr or "bundle" not in pr:
                judge_results[cid] = {"verdict": "FAIL", "reasoning_note": "Missing parsed plan.", "issues": pr["issues"]}
            else:
                judgeable.append((r, pr["plan"], pr["bundle"]))

        if judgeable:
            batch_size = 5
            batches = [judgeable[i : i + batch_size] for i in range(0, len(judgeable), batch_size)]
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futs = [pool.submit(judge_batch_qualitative, b, media_index, client) for b in batches]
                for fut in tqdm(as_completed(futs), total=len(futs), desc="Running LLM judge"):
                    by_cid, ju = fut.result()
                    with cache_lock:
                        judge_results.update(by_cid)
                        if ju:
                            judge_usages.append(ju)
                        cached_judge["results"] = judge_results
                        cached_judge["usages"] = judge_usages
                        CACHE_DIR.mkdir(parents=True, exist_ok=True)
                        judge_cache_path.write_text(
                            json.dumps(cached_judge, indent=2, ensure_ascii=False), encoding="utf-8"
                        )

    # Assemble per-case verdicts
    pass_cnt = 0
    warn_cnt = 0
    fail_cnt = 0
    verdict_lines = [
        "| case_id | Verdict | Evidence | Reasoning | Decision | Summary |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for r in reqs:
        cid = r["case_id"]
        pr = prog_results[cid]
        jr = judge_results.get(cid, {})
        ev_flag = "PASS" if pr["evidence_ok"] else "FAIL"
        re_flag = "PASS" if pr["reasoning_ok"] else "FAIL"
        de_flag = "PASS" if pr["decision_ok"] else "FAIL"

        all_issues = list(pr["issues"]) + list(jr.get("issues", []))
        if not (pr["evidence_ok"] and pr["reasoning_ok"] and pr["decision_ok"]) or jr.get("verdict") == "FAIL":
            verdict = "FAIL"
            fail_cnt += 1
        elif jr.get("verdict") == "WARN" or all_issues:
            verdict = "WARN"
            warn_cnt += 1
        else:
            verdict = "PASS"
            pass_cnt += 1

        note = jr.get("reasoning_note") or ("; ".join(all_issues) if all_issues else "All evidence, cutoff, math, and limit checks passed.")
        note_clean = note.replace("|", "/").replace("\n", " ").strip()
        verdict_lines.append(f"| {cid} | {verdict} | {ev_flag} | {re_flag} | {de_flag} | {note_clean} |")

    eval_md = "\n".join(
        [
            "# Agent Evaluation Report",
            "",
            f"- **Requests evaluated:** {len(reqs)}",
            f"- **PASS:** {pass_cnt}",
            f"- **WARN:** {warn_cnt}",
            f"- **FAIL:** {fail_cnt}",
            "",
            "## Per-Case Verdicts",
            "",
            *verdict_lines,
            "",
        ]
    )

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "evaluation.md").write_text(eval_md, encoding="utf-8", newline="\n")
    usage_md = generate_usage_report(len(reqs), traces, judge_usages)
    (EVAL_DIR / "usage_report.md").write_text(usage_md, encoding="utf-8", newline="\n")

    return {"total": len(reqs), "pass": pass_cnt, "warn": warn_cnt, "fail": fail_cnt}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate agent outputs and traces.")
    parser.add_argument("--requests", type=Path, default=MARKETING_REQUESTS_CSV)
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV_PATH)
    parser.add_argument("--no-judge", action="store_true", help="Run programmatic checks only (no LLM judge).")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    summary = run_evaluation(
        requests_csv=args.requests,
        output_csv=args.output,
        with_judge=not args.no_judge,
        limit=args.limit,
    )
    print("Evaluation complete:", summary)
