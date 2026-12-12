"""CLI entry point for generating campaign plans (sample calibration or full 500-case run)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import _make_client, run_case_agent
from config import (
    MARKETING_REQUESTS_CSV,
    MAX_WORKERS,
    MEDIA_INDEX_PATH,
    OUTPUT_CSV_PATH,
    SAMPLE_OUTPUT_CSV,
    SAMPLE_REQUESTS_CSV,
    TRACES_DIR,
)
from data.db import DatasetStore
from evaluation.checks import compare_against_samples
from evaluation.main import run_evaluation

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _format_num(val: float | int) -> str:
    f = float(val)
    if abs(f - round(f)) < 1e-6:
        return str(int(round(f)))
    return str(round(f, 2))


def plan_to_csv_row(case_id: str, plan: dict[str, Any]) -> dict[str, str]:
    return {
        "case_id": case_id,
        "allocations_json": json.dumps(plan["allocations_json"], separators=(",", ":"), ensure_ascii=False),
        "unallocated_budget_usd": _format_num(plan["unallocated_budget_usd"]),
        "decision_metrics_json": json.dumps(plan["decision_metrics_json"], separators=(",", ":"), ensure_ascii=False),
        "creative_recommendations_json": json.dumps(
            plan["creative_recommendations_json"], separators=(",", ":"), ensure_ascii=False
        ),
        "comparisons_json": json.dumps(plan["comparisons_json"], separators=(",", ":"), ensure_ascii=False),
        "evidence_refs_json": json.dumps(plan["evidence_refs_json"], separators=(",", ":"), ensure_ascii=False),
        "rationale": str(plan["rationale"]).replace("\r", " ").replace("\n", " ").strip(),
    }


def write_output_csv(rows: list[dict[str, str]], dest: Path) -> None:
    """Write output CSV in UTF-8 with LF line endings and exact column order."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_pipeline(
    requests_csv: Path,
    dest_csv: Path,
    limit: int | None = None,
    run_eval: bool = True,
    with_judge: bool = True,
    compare_sample: bool = False,
    resume: bool = False,
) -> None:
    store = DatasetStore()
    reqs = store.load_requests(requests_csv)
    if limit is not None:
        reqs = reqs[:limit]

    media_index: dict[str, Any] = {}
    if MEDIA_INDEX_PATH.exists():
        media_index = json.loads(MEDIA_INDEX_PATH.read_text(encoding="utf-8"))
    else:
        print("WARNING: media_index.json not found. Run `python code/media_indexer.py` first for full VLM grounding.")

    client = _make_client()
    results_by_cid: dict[str, dict[str, Any]] = {}
    pending_reqs: list[dict[str, Any]] = []

    for req in reqs:
        cid = req["case_id"]
        trace_path = TRACES_DIR / f"{cid}.json"
        if resume and trace_path.exists():
            tr = json.loads(trace_path.read_text(encoding="utf-8"))
            if not tr.get("final_errors") and tr.get("plan"):
                results_by_cid[cid] = tr
                continue
        pending_reqs.append(req)

    if resume and results_by_cid:
        print(f"Resuming: loaded {len(results_by_cid)} clean cached traces; {len(pending_reqs)} remaining.")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = {
            pool.submit(run_case_agent, store, req, media_index, client, True): req["case_id"]
            for req in pending_reqs
        }
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Running campaign agent"):
            cid = futs[fut]
            trace = fut.result()
            results_by_cid[cid] = trace

    # Preserve exact request ordering
    csv_rows = [plan_to_csv_row(req["case_id"], results_by_cid[req["case_id"]]["plan"]) for req in reqs]
    write_output_csv(csv_rows, dest_csv)
    print(f"Wrote {len(csv_rows)} rows to {dest_csv}")

    errs_count = sum(1 for r in results_by_cid.values() if r.get("final_errors"))
    print(f"Cases with remaining verifier errors: {errs_count}/{len(reqs)}")

    if compare_sample:
        with open(SAMPLE_OUTPUT_CSV, encoding="utf-8") as f:
            s_outs = {row["case_id"]: row for row in csv.DictReader(f)}
        pred_map = {row["case_id"]: row for row in csv_rows}
        comp = compare_against_samples(reqs, s_outs, pred_map)
        print(
            f"Sample calibration: alloc={comp['exact_alloc']}/{comp['total']}, "
            f"unalloc={comp['exact_unalloc']}/{comp['total']}, "
            f"dm_status_limit={comp['dm_matches']}/{comp['dm_total']}"
        )

    if run_eval:
        summary = run_evaluation(
            requests_csv=requests_csv,
            output_csv=dest_csv,
            with_judge=with_judge,
            limit=limit,
        )
        print("Evaluation summary:", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate campaign planning agent.")
    parser.add_argument("--sample", action="store_true", help="Run on 37 sample requests instead of 500 scored requests.")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N requests.")
    parser.add_argument("--output", type=Path, default=None, help="Destination CSV path.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip evaluation pass after generating CSV.")
    parser.add_argument("--no-judge", action="store_true", help="Run programmatic evaluator without LLM judge.")
    parser.add_argument("--resume", action="store_true", help="Reuse clean cached traces in code/traces/.")
    args = parser.parse_args()

    req_csv = SAMPLE_REQUESTS_CSV if args.sample else MARKETING_REQUESTS_CSV
    out_csv = args.output or (Path("code/cache/sample_pred.csv") if args.sample else OUTPUT_CSV_PATH)
    run_pipeline(
        requests_csv=req_csv,
        dest_csv=out_csv,
        limit=args.limit,
        run_eval=not args.skip_eval,
        with_judge=not args.no_judge,
        compare_sample=args.sample,
        resume=args.resume,
    )
