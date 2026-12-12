"""Read-only SQLite and brief query layer enforcing strict as_of cutoffs."""

from __future__ import annotations

import csv
import glob
import re
import sqlite3
from pathlib import Path
from typing import Any

from config import DATASET_DIR


class DatasetStore:
    """Read-only accessor for all challenge SQLite databases, CSVs, and briefs."""

    def __init__(self, dataset_dir: Path | None = None) -> None:
        self.dataset_dir = Path(dataset_dir or DATASET_DIR)
        self._briefs_by_campaign: dict[str, dict[str, str]] | None = None

    def _connect(self, db_name: str) -> sqlite3.Connection:
        db_path = self.dataset_dir / db_name
        # Open read-only via URI so dataset files are never mutated.
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def load_requests(self, csv_path: Path) -> list[dict[str, Any]]:
        """Load marketing request rows from CSV with parsed numeric fields."""
        rows: list[dict[str, Any]] = []
        with open(csv_path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows.append(
                    {
                        "case_id": row["case_id"],
                        "campaign_id": row["campaign_id"],
                        "question": row["question"],
                        "as_of": row["as_of"],
                        "decision_deadline": row["decision_deadline"],
                        "budget_usd": float(row["budget_usd"]),
                        "objective": row["objective"],
                        "success_event": row["success_event"],
                        "outcome_value_usd": float(row["outcome_value_usd"])
                        if row["outcome_value_usd"] != ""
                        else None,
                        "incentive_cost_usd": float(row["incentive_cost_usd"])
                        if row["incentive_cost_usd"] != ""
                        else None,
                        "secondary_metric": row["secondary_metric"],
                        "secondary_operator": row["secondary_operator"],
                        "secondary_limit_pct": float(row["secondary_limit_pct"]),
                    }
                )
        return rows

    def get_campaign_brief(self, campaign_id: str) -> dict[str, str]:
        """Return the campaign brief markdown text and source filename for campaign_id."""
        if self._briefs_by_campaign is None:
            self._briefs_by_campaign = {}
            for path_str in sorted(glob.glob(str(self.dataset_dir / "campaign_briefs" / "*.md"))):
                p = Path(path_str)
                text = p.read_text(encoding="utf-8")
                m = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text)
                if m:
                    self._briefs_by_campaign[m.group(1)] = {
                        "campaign_id": m.group(1),
                        "file": f"campaign_briefs/{p.name}",
                        "content": text,
                    }
        return self._briefs_by_campaign.get(
            campaign_id,
            {"campaign_id": campaign_id, "file": "", "content": ""},
        )

    @staticmethod
    def _fmt_ms(ms: int) -> str:
        sec = ms / 1000.0
        mins = int(sec // 60)
        rem = sec - mins * 60
        if abs(rem - round(rem)) < 1e-6:
            return f"{mins:02d}:{int(round(rem)):02d}"
        return f"{mins:02d}:{rem:04.1f}"

    @staticmethod
    def _eval_secondary_limit(
        value: float | None, operator: str, limit_pct: float
    ) -> bool | None:
        if value is None:
            return None
        if operator == "<=":
            return value <= limit_pct
        if operator == ">=":
            return value >= limit_pct
        raise ValueError(f"Unsupported secondary operator: {operator}")

    def resolve_latest_outcome(
        self,
        conn_o: sqlite3.Connection,
        delivery_id: str,
        event: str,
        as_of: str,
    ) -> dict[str, Any]:
        """Resolve the latest outcome_reports snapshot on or before as_of."""
        row = conn_o.execute(
            """
            SELECT report_id, delivery_id, event, stage, count, reported_on, settles_on, measurement_definition
            FROM outcome_reports
            WHERE delivery_id = ? AND event = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            LIMIT 1
            """,
            (delivery_id, event, as_of),
        ).fetchone()

        future_rows = conn_o.execute(
            """
            SELECT report_id, reported_on, settles_on
            FROM outcome_reports
            WHERE delivery_id = ? AND event = ? AND reported_on > ?
            ORDER BY reported_on ASC
            """,
            (delivery_id, event, as_of),
        ).fetchall()

        if row is None:
            return {
                "report_id": None,
                "status": "unavailable",
                "count": None,
                "reported_on": None,
                "settles_on": None,
                "measurement_definition": None,
                "expected_later": [dict(r) for r in future_rows],
            }

        is_pending = row["count"] is None or (
            row["settles_on"] is not None and row["settles_on"] > as_of
        )
        return {
            "report_id": row["report_id"],
            "status": "pending" if is_pending else "confirmed",
            "count": None if is_pending else int(row["count"]),
            "reported_on": row["reported_on"],
            "settles_on": row["settles_on"],
            "measurement_definition": row["measurement_definition"],
        }

    def resolve_latest_secondary(
        self,
        conn_sec: sqlite3.Connection,
        delivery_id: str,
        metric: str,
        as_of: str,
        operator: str,
        limit_pct: float,
    ) -> dict[str, Any]:
        """Resolve the latest secondary_reports snapshot on or before as_of."""
        row = conn_sec.execute(
            """
            SELECT report_id, delivery_id, metric, numerator, denominator, window_days, reported_on, settles_on
            FROM secondary_reports
            WHERE delivery_id = ? AND metric = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            LIMIT 1
            """,
            (delivery_id, metric, as_of),
        ).fetchone()

        if row is None:
            return {
                "report_id": None,
                "metric": metric,
                "status": "unavailable",
                "numerator": None,
                "denominator": None,
                "value": None,
                "unit": "percent",
                "window_days": None,
                "reported_on": None,
                "settles_on": None,
                "operator": operator,
                "limit": limit_pct,
                "meets_limit": None,
            }

        is_pending = row["numerator"] is None or (
            row["settles_on"] is not None and row["settles_on"] > as_of
        )
        if is_pending:
            return {
                "report_id": row["report_id"],
                "metric": metric,
                "status": "pending",
                "numerator": None,
                "denominator": row["denominator"],
                "value": None,
                "unit": "percent",
                "window_days": row["window_days"],
                "reported_on": row["reported_on"],
                "settles_on": row["settles_on"],
                "operator": operator,
                "limit": limit_pct,
                "meets_limit": None,
            }

        denom = row["denominator"]
        num = row["numerator"]
        if denom is None or denom == 0:
            return {
                "report_id": row["report_id"],
                "metric": metric,
                "status": "unavailable",
                "numerator": num,
                "denominator": denom,
                "value": None,
                "unit": "percent",
                "window_days": row["window_days"],
                "reported_on": row["reported_on"],
                "settles_on": row["settles_on"],
                "operator": operator,
                "limit": limit_pct,
                "meets_limit": None,
            }

        pct_val = round(100.0 * num / denom, 2)
        return {
            "report_id": row["report_id"],
            "metric": metric,
            "status": "confirmed",
            "numerator": int(num),
            "denominator": int(denom),
            "value": pct_val,
            "unit": "percent",
            "window_days": row["window_days"],
            "reported_on": row["reported_on"],
            "settles_on": row["settles_on"],
            "operator": operator,
            "limit": limit_pct,
            "meets_limit": self._eval_secondary_limit(pct_val, operator, limit_pct),
        }

    def resolve_ad_limits(
        self,
        conn_lim: sqlite3.Connection,
        scope_id: str,
        ad_id: str,
        as_of: str,
    ) -> dict[str, Any]:
        """Resolve active ad_limits (reported_on <= as_of AND effective_on <= as_of) and upcoming limits."""
        rows = conn_lim.execute(
            """
            SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, effective_on, reported_on, reason
            FROM ad_limits
            WHERE scope_id = ? AND ad_id = ?
            ORDER BY effective_on ASC, reported_on ASC, limit_id ASC
            """,
            (scope_id, ad_id),
        ).fetchall()

        active_rows = [
            dict(r) for r in rows if r["reported_on"] <= as_of and r["effective_on"] <= as_of
        ]
        # Only limits already reported by as_of with future effective_on are visible as upcoming.
        upcoming_rows = [
            dict(r) for r in rows if r["reported_on"] <= as_of and r["effective_on"] > as_of
        ]

        return {
            "active": active_rows[-1] if active_rows else None,
            "upcoming": upcoming_rows,
        }

    def _compute_primary_metric(
        self,
        objective: str,
        spend_usd: float,
        outcomes: int | None,
        status: str,
        outcome_value_usd: float | None,
        incentive_cost_usd: float | None,
    ) -> dict[str, Any]:
        if status != "confirmed" or outcomes is None:
            unit = "count" if objective == "max_confirmed_outcomes" else "USD"
            return {"name": objective, "value": None, "unit": unit, "status": status}

        if objective == "cost_per_outcome":
            if outcomes == 0:
                return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}
            return {
                "name": objective,
                "value": round(spend_usd / outcomes, 2),
                "unit": "USD",
                "status": "confirmed",
            }
        if objective == "max_confirmed_outcomes":
            return {
                "name": objective,
                "value": int(outcomes),
                "unit": "count",
                "status": "confirmed",
            }
        if objective == "net_value":
            if outcome_value_usd is None:
                return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}
            unit_net = outcome_value_usd - (incentive_cost_usd or 0.0)
            return {
                "name": objective,
                "value": round(outcomes * unit_net - spend_usd, 2),
                "unit": "USD",
                "status": "confirmed",
            }
        raise ValueError(f"Unsupported objective: {objective}")

    def get_delivery_record(
        self,
        delivery_id: str,
        as_of: str,
        success_event: str | None = None,
        secondary_metric: str | None = None,
        objective: str = "cost_per_outcome",
        secondary_operator: str = "<=",
        secondary_limit_pct: float = 0.0,
        outcome_value_usd: float | None = None,
        incentive_cost_usd: float | None = None,
    ) -> dict[str, Any] | None:
        """Fetch a single delivery with scope, ad, funnel, outcome, secondary, and video segments as of as_of."""
        with (
            self._connect("delivery_report.sqlite") as conn_d,
            self._connect("case_scopes.sqlite") as conn_s,
            self._connect("ads.sqlite") as conn_ads,
            self._connect("outcome_reports.sqlite") as conn_o,
            self._connect("secondary_reports.sqlite") as conn_sec,
            self._connect("video_segment_metrics.sqlite") as conn_vid,
        ):
            d_row = conn_d.execute(
                "SELECT * FROM delivery_report WHERE delivery_id = ?", (delivery_id,)
            ).fetchone()
            if d_row is None:
                return None

            s_row = conn_s.execute(
                "SELECT * FROM case_scopes WHERE scope_id = ?", (d_row["scope_id"],)
            ).fetchone()
            ad_row = conn_ads.execute(
                "SELECT * FROM ads WHERE ad_id = ?", (d_row["ad_id"],)
            ).fetchone()

            # Latest snapshots for all funnel/outcome events on this delivery as of as_of
            all_events = [
                r[0]
                for r in conn_o.execute(
                    "SELECT DISTINCT event FROM outcome_reports WHERE delivery_id = ? AND reported_on <= ?",
                    (delivery_id, as_of),
                ).fetchall()
            ]
            funnel_snapshots: dict[str, Any] = {}
            outcome_snapshots: dict[str, Any] = {}
            for ev in all_events:
                snap = self.resolve_latest_outcome(conn_o, delivery_id, ev, as_of)
                stage_row = conn_o.execute(
                    "SELECT stage FROM outcome_reports WHERE delivery_id = ? AND event = ? LIMIT 1",
                    (delivery_id, ev),
                ).fetchone()
                if stage_row and stage_row["stage"] == "funnel":
                    funnel_snapshots[ev] = snap
                else:
                    outcome_snapshots[ev] = snap

            # Target outcome & secondary if specified (else pick available)
            target_event = success_event or (next(iter(outcome_snapshots)) if outcome_snapshots else None)
            outcome_res = (
                self.resolve_latest_outcome(conn_o, delivery_id, target_event, as_of)
                if target_event
                else None
            )

            sec_metrics = [
                r[0]
                for r in conn_sec.execute(
                    "SELECT DISTINCT metric FROM secondary_reports WHERE delivery_id = ? AND reported_on <= ?",
                    (delivery_id, as_of),
                ).fetchall()
            ]
            target_sec = secondary_metric or (sec_metrics[0] if sec_metrics else None)
            sec_res = (
                self.resolve_latest_secondary(
                    conn_sec, delivery_id, target_sec, as_of, secondary_operator, secondary_limit_pct
                )
                if target_sec
                else None
            )

            pri_res = (
                self._compute_primary_metric(
                    objective,
                    float(d_row["spend_usd"]),
                    outcome_res["count"],
                    outcome_res["status"],
                    outcome_value_usd,
                    incentive_cost_usd,
                )
                if outcome_res
                else None
            )

            vid_rows = conn_vid.execute(
                """
                SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                       playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
                FROM video_segment_metrics
                WHERE delivery_id = ? AND reported_on <= ?
                ORDER BY segment_start_ms ASC
                """,
                (delivery_id, as_of),
            ).fetchall()
            segments = []
            for vr in vid_rows:
                seg = dict(vr)
                starts = seg["playbacks_at_start"]
                seg["timestamp_range"] = f"{self._fmt_ms(seg['segment_start_ms'])}–{self._fmt_ms(seg['segment_end_ms'])}"
                seg["retention_pct"] = round(100.0 * seg["playbacks_at_end"] / starts, 2) if starts else None
                seg["cta_rate_pct"] = (
                    round(100.0 * seg["cta_clicks"] / starts, 2)
                    if (starts and seg["cta_clicks"] is not None)
                    else None
                )
                segments.append(seg)

            return {
                "delivery": dict(d_row),
                "scope": dict(s_row) if s_row else None,
                "ad": dict(ad_row) if ad_row else None,
                "funnel_snapshots": funnel_snapshots,
                "outcome_snapshots": outcome_snapshots,
                "target_outcome": outcome_res,
                "target_secondary": sec_res,
                "primary_metric": pri_res,
                "video_segments": segments,
            }

    def get_case_bundle(self, req: dict[str, Any]) -> dict[str, Any]:
        """Assemble full ground-truth evidence bundle for a marketing request at as_of."""
        case_id = req["case_id"]
        campaign_id = req["campaign_id"]
        as_of = req["as_of"]
        objective = req["objective"]
        success_event = req["success_event"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_lim = req["secondary_limit_pct"]
        outcome_val = req["outcome_value_usd"]
        incentive_cost = req["incentive_cost_usd"]

        brief = self.get_campaign_brief(campaign_id)

        with (
            self._connect("case_scopes.sqlite") as conn_s,
            self._connect("ad_limits.sqlite") as conn_lim,
            self._connect("delivery_report.sqlite") as conn_d,
            self._connect("outcome_reports.sqlite") as conn_o,
            self._connect("secondary_reports.sqlite") as conn_sec,
            self._connect("ads.sqlite") as conn_ads,
            self._connect("ab_tests.sqlite") as conn_ab,
            self._connect("video_segment_metrics.sqlite") as conn_vid,
        ):
            scopes = [
                dict(r)
                for r in conn_s.execute(
                    "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id ASC",
                    (case_id,),
                ).fetchall()
            ]
            scope_map = {s["scope_id"]: s for s in scopes}
            scope_ids = list(scope_map.keys())

            deliveries_raw: list[dict[str, Any]] = []
            if scope_ids:
                ph = ",".join("?" * len(scope_ids))
                deliveries_raw = [
                    dict(r)
                    for r in conn_d.execute(
                        f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) ORDER BY delivery_id ASC",
                        scope_ids,
                    ).fetchall()
                ]

            # Ads for this campaign (both campaign and peer)
            ads_rows = [
                dict(r)
                for r in conn_ads.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id ASC",
                    (campaign_id,),
                ).fetchall()
            ]
            ads_map = {a["ad_id"]: a for a in ads_rows}

            # Peer deliveries for peer ads of this campaign (on or before as_of)
            peer_ad_ids = [a["ad_id"] for a in ads_rows if a["ad_source"] == "peer"]
            peer_deliveries: list[dict[str, Any]] = []
            if peer_ad_ids:
                ph_p = ",".join("?" * len(peer_ad_ids))
                p_rows = conn_d.execute(
                    f"SELECT * FROM delivery_report WHERE ad_id IN ({ph_p}) AND delivery_date <= ? ORDER BY delivery_id ASC",
                    (*peer_ad_ids, as_of),
                ).fetchall()
                for pr in p_rows:
                    pd = dict(pr)
                    p_scope = conn_s.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (pd["scope_id"],)).fetchone()
                    pd["scope"] = dict(p_scope) if p_scope else None
                    # Latest outcome/secondary snapshots on or before as_of
                    p_ev_rows = conn_o.execute(
                        "SELECT DISTINCT event, stage FROM outcome_reports WHERE delivery_id = ? AND reported_on <= ?",
                        (pd["delivery_id"], as_of),
                    ).fetchall()
                    pd["outcomes"] = {
                        r["event"]: {
                            "stage": r["stage"],
                            **self.resolve_latest_outcome(conn_o, pd["delivery_id"], r["event"], as_of),
                        }
                        for r in p_ev_rows
                    }
                    p_sec_rows = conn_sec.execute(
                        "SELECT DISTINCT metric FROM secondary_reports WHERE delivery_id = ? AND reported_on <= ?",
                        (pd["delivery_id"], as_of),
                    ).fetchall()
                    pd["secondary"] = {
                        r["metric"]: self.resolve_latest_secondary(
                            conn_sec, pd["delivery_id"], r["metric"], as_of, sec_op, sec_lim
                        )
                        for r in p_sec_rows
                    }
                    peer_deliveries.append(pd)

            # Enrich each delivery with cutoff-gated snapshots
            deliveries_enriched: list[dict[str, Any]] = []
            delivery_map: dict[str, dict[str, Any]] = {}
            for d in deliveries_raw:
                did = d["delivery_id"]
                sc = scope_map[d["scope_id"]]
                out_res = self.resolve_latest_outcome(conn_o, did, success_event, as_of)
                sec_res = self.resolve_latest_secondary(
                    conn_sec, did, sec_metric, as_of, sec_op, sec_lim
                )
                pri_res = self._compute_primary_metric(
                    objective,
                    float(d["spend_usd"]),
                    out_res["count"],
                    out_res["status"],
                    outcome_val,
                    incentive_cost,
                )

                # Funnel snapshots on or before as_of
                funnel_events = [
                    r[0]
                    for r in conn_o.execute(
                        "SELECT DISTINCT event FROM outcome_reports WHERE delivery_id = ? AND stage = 'funnel' AND reported_on <= ?",
                        (did, as_of),
                    ).fetchall()
                ]
                funnel_snaps = {
                    ev: self.resolve_latest_outcome(conn_o, did, ev, as_of) for ev in funnel_events
                }

                # Active and upcoming ad limits for this (scope_id, ad_id)
                lim_info = self.resolve_ad_limits(conn_lim, d["scope_id"], d["ad_id"], as_of)

                # Compute effective spend cap for this (ad_id, scope_id)
                scope_cap = sc["max_spend_usd"]
                active_lim = lim_info["active"]
                ad_cap = active_lim["max_spend_usd"] if active_lim else None
                effective_cap = None
                if sc["eligible"] == 0:
                    effective_cap = 0.0
                else:
                    caps = [c for c in (scope_cap, ad_cap, req["budget_usd"]) if c is not None]
                    effective_cap = min(caps) if caps else req["budget_usd"]
                    if active_lim and active_lim["remaining_capacity"] == 0:
                        effective_cap = 0.0

                enriched = {
                    **d,
                    "eligible": sc["eligible"],
                    "scope_max_spend_usd": scope_cap,
                    "ad_limit": active_lim,
                    "upcoming_ad_limits": lim_info["upcoming"],
                    "effective_max_spend_usd": effective_cap,
                    "outcome": out_res,
                    "secondary": sec_res,
                    "primary": pri_res,
                    "funnel": funnel_snaps,
                }
                deliveries_enriched.append(enriched)
                delivery_map[did] = enriched

            # Also check ad_limits for (scope_id, ad_id) pairs that might exist even without delivery
            extra_limits: list[dict[str, Any]] = []
            if scope_ids:
                ph = ",".join("?" * len(scope_ids))
                lim_pairs = conn_lim.execute(
                    f"SELECT DISTINCT scope_id, ad_id FROM ad_limits WHERE scope_id IN ({ph})",
                    scope_ids,
                ).fetchall()
                for row in lim_pairs:
                    extra_limits.append(
                        {
                            "scope_id": row["scope_id"],
                            "ad_id": row["ad_id"],
                            **self.resolve_ad_limits(conn_lim, row["scope_id"], row["ad_id"], as_of),
                        }
                    )

            # Aggregate per (ad_id, scope_id) for decision_metrics_json
            grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for d in deliveries_enriched:
                grouped.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

            ad_scope_metrics: list[dict[str, Any]] = []
            for (ad_id, scope_id), dlist in grouped.items():
                sc = scope_map[scope_id]
                total_spend = round(sum(float(x["spend_usd"]) for x in dlist), 2)
                out_statuses = [x["outcome"]["status"] for x in dlist]
                if all(st == "confirmed" for st in out_statuses):
                    total_outcomes: int | None = sum(int(x["outcome"]["count"]) for x in dlist)
                    out_status = "confirmed"
                elif any(st == "pending" for st in out_statuses):
                    total_outcomes = None
                    out_status = "pending"
                else:
                    total_outcomes = None
                    out_status = "unavailable"

                pri = self._compute_primary_metric(
                    objective, total_spend, total_outcomes, out_status, outcome_val, incentive_cost
                )

                sec_statuses = [x["secondary"]["status"] for x in dlist]
                if all(st == "confirmed" for st in sec_statuses):
                    tot_num = sum(int(x["secondary"]["numerator"]) for x in dlist)
                    tot_den = sum(int(x["secondary"]["denominator"]) for x in dlist)
                    if tot_den == 0:
                        sec_agg = {
                            "name": sec_metric,
                            "value": None,
                            "unit": "percent",
                            "status": "unavailable",
                            "operator": sec_op,
                            "limit": sec_lim,
                            "meets_limit": None,
                            "numerator": tot_num,
                            "denominator": tot_den,
                        }
                    else:
                        sec_val = round(100.0 * tot_num / tot_den, 2)
                        sec_agg = {
                            "name": sec_metric,
                            "value": sec_val,
                            "unit": "percent",
                            "status": "confirmed",
                            "operator": sec_op,
                            "limit": sec_lim,
                            "meets_limit": self._eval_secondary_limit(sec_val, sec_op, sec_lim),
                            "numerator": tot_num,
                            "denominator": tot_den,
                        }
                elif any(st == "pending" for st in sec_statuses):
                    sec_agg = {
                        "name": sec_metric,
                        "value": None,
                        "unit": "percent",
                        "status": "pending",
                        "operator": sec_op,
                        "limit": sec_lim,
                        "meets_limit": None,
                        "numerator": None,
                        "denominator": dlist[0]["secondary"]["denominator"] if len(dlist) == 1 else None,
                    }
                else:
                    sec_agg = {
                        "name": sec_metric,
                        "value": None,
                        "unit": "percent",
                        "status": "unavailable",
                        "operator": sec_op,
                        "limit": sec_lim,
                        "meets_limit": None,
                        "numerator": None,
                        "denominator": None,
                    }

                lim_info = self.resolve_ad_limits(conn_lim, scope_id, ad_id, as_of)
                active_lim = lim_info["active"]
                caps = [
                    c
                    for c in (
                        sc["max_spend_usd"],
                        active_lim["max_spend_usd"] if active_lim else None,
                        req["budget_usd"],
                    )
                    if c is not None
                ]
                eff_cap = 0.0 if sc["eligible"] == 0 else (min(caps) if caps else req["budget_usd"])
                if active_lim and active_lim["remaining_capacity"] == 0:
                    eff_cap = 0.0

                ad_scope_metrics.append(
                    {
                        "ad_variant_id": ad_id,
                        "scope": {"scope_id": scope_id},
                        "eligible": sc["eligible"],
                        "delivery_ids": [x["delivery_id"] for x in dlist],
                        "outcome_report_ids": [x["outcome"]["report_id"] for x in dlist if x["outcome"]["report_id"]],
                        "secondary_report_ids": [x["secondary"]["report_id"] for x in dlist if x["secondary"]["report_id"]],
                        "ad_limit": active_lim,
                        "upcoming_ad_limits": lim_info["upcoming"],
                        "scope_max_spend_usd": sc["max_spend_usd"],
                        "effective_max_spend_usd": eff_cap,
                        "spend_usd": total_spend,
                        "qualifying_outcomes": total_outcomes,
                        "primary": pri,
                        "secondary": sec_agg,
                    }
                )

            # A/B tests linked to this case's deliveries on or before as_of
            ab_tests: list[dict[str, Any]] = []
            dids = list(delivery_map.keys())
            if dids:
                ph = ",".join("?" * len(dids))
                ab_rows = conn_ab.execute(
                    f"""
                    SELECT comparison_id, arm_id, delivery_id, assignment_method, changed_element, held_fixed, reported_on
                    FROM ab_tests
                    WHERE delivery_id IN ({ph}) AND reported_on <= ?
                    ORDER BY comparison_id ASC, arm_id ASC, delivery_id ASC
                    """,
                    (*dids, as_of),
                ).fetchall()

                by_comp: dict[str, dict[str, Any]] = {}
                for r in ab_rows:
                    comp = by_comp.setdefault(
                        r["comparison_id"],
                        {
                            "comparison_id": r["comparison_id"],
                            "reported_on": r["reported_on"],
                            "arms": {},
                        },
                    )
                    arm = comp["arms"].setdefault(
                        r["arm_id"],
                        {
                            "arm_id": r["arm_id"],
                            "delivery_ids": [],
                            "assignment_method": r["assignment_method"],
                            "changed_element": r["changed_element"],
                            "held_fixed": r["held_fixed"],
                        },
                    )
                    arm["delivery_ids"].append(r["delivery_id"])

                for comp in by_comp.values():
                    for arm in comp["arms"].values():
                        arm_dels = [delivery_map[did] for did in arm["delivery_ids"]]
                        arm["ad_ids"] = sorted({x["ad_id"] for x in arm_dels})
                        arm["scope_ids"] = sorted({x["scope_id"] for x in arm_dels})
                        arm_spend = round(sum(float(x["spend_usd"]) for x in arm_dels), 2)
                        arm["spend_usd"] = arm_spend
                        if all(x["outcome"]["status"] == "confirmed" for x in arm_dels):
                            arm_out = sum(int(x["outcome"]["count"]) for x in arm_dels)
                            arm["qualifying_outcomes"] = arm_out
                            arm["primary"] = self._compute_primary_metric(
                                objective, arm_spend, arm_out, "confirmed", outcome_val, incentive_cost
                            )
                        else:
                            arm["qualifying_outcomes"] = None
                            arm["primary"] = self._compute_primary_metric(
                                objective, arm_spend, None, "pending", outcome_val, incentive_cost
                            )

                        if all(x["secondary"]["status"] == "confirmed" for x in arm_dels):
                            num = sum(int(x["secondary"]["numerator"]) for x in arm_dels)
                            den = sum(int(x["secondary"]["denominator"]) for x in arm_dels)
                            val = round(100.0 * num / den, 2) if den else None
                            arm["secondary"] = {
                                "metric": sec_metric,
                                "numerator": num,
                                "denominator": den,
                                "value": val,
                                "status": "confirmed" if val is not None else "unavailable",
                                "meets_limit": self._eval_secondary_limit(val, sec_op, sec_lim),
                            }
                        else:
                            arm["secondary"] = {
                                "metric": sec_metric,
                                "numerator": None,
                                "denominator": None,
                                "value": None,
                                "status": "pending",
                                "meets_limit": None,
                            }
                    ab_tests.append(comp)

            # Video segment metrics for this case's deliveries on or before as_of
            video_segments: list[dict[str, Any]] = []
            if dids:
                ph = ",".join("?" * len(dids))
                v_rows = conn_vid.execute(
                    f"""
                    SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                           playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
                    FROM video_segment_metrics
                    WHERE delivery_id IN ({ph}) AND reported_on <= ?
                    ORDER BY delivery_id ASC, segment_start_ms ASC
                    """,
                    (*dids, as_of),
                ).fetchall()
                for vr in v_rows:
                    seg = dict(vr)
                    d_obj = delivery_map[seg["delivery_id"]]
                    seg["ad_id"] = d_obj["ad_id"]
                    seg["scope_id"] = d_obj["scope_id"]
                    seg["timestamp_range"] = f"{self._fmt_ms(seg['segment_start_ms'])}–{self._fmt_ms(seg['segment_end_ms'])}"
                    starts = seg["playbacks_at_start"]
                    seg["retention_pct"] = round(100.0 * seg["playbacks_at_end"] / starts, 2) if starts else None
                    seg["cta_rate_pct"] = (
                        round(100.0 * seg["cta_clicks"] / starts, 2)
                        if (starts and seg["cta_clicks"] is not None)
                        else None
                    )
                    video_segments.append(seg)

        return {
            "request": req,
            "brief": brief,
            "scopes": scopes,
            "ads": ads_map,
            "peer_deliveries": peer_deliveries,
            "deliveries": deliveries_enriched,
            "ad_scope_metrics": ad_scope_metrics,
            "ad_limits_all": extra_limits,
            "ab_tests": ab_tests,
            "video_segments": video_segments,
        }
