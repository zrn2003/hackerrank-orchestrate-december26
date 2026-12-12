"""One-time multimodal indexer for all images and videos in dataset/media/.

Extracts keyframes via PyAV, spoken transcripts via faster-whisper, and structured
visual/timestamped descriptions via a Vision-Language Model, caching results to
code/cache/media_index.json and token usage to code/cache/media_index_usage.json.
"""

from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import av
from openai import OpenAI
from PIL import Image

from config import (
    AGENT_FALLBACK_MODELS,
    CACHE_DIR,
    DATASET_DIR,
    LLM_API_KEY,
    LLM_BASE_URL,
    MEDIA_INDEX_PATH,
    VLM_MODEL,
    estimate_cost_usd,
    extract_usage_tokens,
)

USAGE_PATH = CACHE_DIR / "media_index_usage.json"


def _encode_pil_jpeg(img: Image.Image, max_width: int = 640, quality: int = 80) -> str:
    img = img.convert("RGB")
    if img.width > max_width:
        ratio = max_width / float(img.width)
        img = img.resize((max_width, max(1, int(img.height * ratio))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _load_ad_metadata() -> dict[str, list[dict[str, Any]]]:
    """Map relative media_path (e.g. media/starbucks/...) -> list of ads rows + video segments."""
    conn_ads = sqlite3.connect(f"file:{(DATASET_DIR / 'ads.sqlite').as_posix()}?mode=ro", uri=True)
    conn_ads.row_factory = sqlite3.Row
    conn_del = sqlite3.connect(f"file:{(DATASET_DIR / 'delivery_report.sqlite').as_posix()}?mode=ro", uri=True)
    conn_del.row_factory = sqlite3.Row
    conn_vid = sqlite3.connect(f"file:{(DATASET_DIR / 'video_segment_metrics.sqlite').as_posix()}?mode=ro", uri=True)
    conn_vid.row_factory = sqlite3.Row

    by_media: dict[str, list[dict[str, Any]]] = {}
    for row in conn_ads.execute("SELECT * FROM ads WHERE media_path != ''").fetchall():
        d = dict(row)
        dels = [
            r["delivery_id"]
            for r in conn_del.execute("SELECT delivery_id FROM delivery_report WHERE ad_id = ?", (d["ad_id"],)).fetchall()
        ]
        segs: list[dict[str, int]] = []
        if dels:
            ph = ",".join("?" * len(dels))
            for sr in conn_vid.execute(
                f"SELECT DISTINCT segment_start_ms, segment_end_ms FROM video_segment_metrics WHERE delivery_id IN ({ph}) ORDER BY segment_start_ms",
                dels,
            ).fetchall():
                segs.append({"start_ms": sr["segment_start_ms"], "end_ms": sr["segment_end_ms"]})
        d["video_segments"] = segs
        by_media.setdefault(d["media_path"], []).append(d)

    conn_ads.close()
    conn_del.close()
    conn_vid.close()
    return by_media


def extract_video_frames_and_audio(
    video_path: Path,
    segment_windows: list[dict[str, int]],
    whisper_model: Any | None = None,
) -> dict[str, Any]:
    """Extract timestamped keyframes and optional Whisper transcript from an MP4."""
    container = av.open(str(video_path))
    duration_sec = float(container.duration / av.time_base) if container.duration else 0.0
    has_audio = len(container.streams.audio) > 0

    # Target timestamps: 0.0, every 1.0s (or 0.5s for <= 10s), plus segment boundaries & midpoints
    step = 0.5 if duration_sec <= 10.0 else 1.0
    targets: set[float] = {0.0}
    t = 0.0
    while t <= duration_sec:
        targets.add(round(t, 2))
        t += step
    for seg in segment_windows:
        s = seg["start_ms"] / 1000.0
        e = min(duration_sec, seg["end_ms"] / 1000.0)
        targets.add(round(s, 2))
        targets.add(round((s + e) / 2.0, 2))
        targets.add(round(max(0.0, e - 0.1), 2))
    sorted_targets = sorted(targets)[:18]  # Keep frame budget compact per video

    frames_b64: list[dict[str, Any]] = []
    if container.streams.video:
        stream = container.streams.video[0]
        target_idx = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            ts = float(frame.pts * stream.time_base)
            while target_idx < len(sorted_targets) and ts >= sorted_targets[target_idx] - 0.08:
                img = frame.to_image()
                frames_b64.append(
                    {
                        "timestamp_sec": round(ts, 2),
                        "timestamp_label": f"{int(ts // 60):02d}:{ts % 60:04.1f}",
                        "b64": _encode_pil_jpeg(img, max_width=512, quality=75),
                    }
                )
                target_idx += 1
            if target_idx >= len(sorted_targets):
                break
    container.close()

    transcript_segments: list[dict[str, Any]] = []
    if has_audio and whisper_model is not None:
        segs, _ = whisper_model.transcribe(str(video_path), beam_size=1)
        for seg in segs:
            txt = seg.text.strip()
            if txt:
                transcript_segments.append(
                    {
                        "start_sec": round(seg.start, 2),
                        "end_sec": round(seg.end, 2),
                        "text": txt,
                    }
                )

    return {
        "duration_sec": round(duration_sec, 2),
        "has_audio": has_audio,
        "frames": frames_b64,
        "transcript": transcript_segments,
    }


def _make_client() -> OpenAI:
    if not LLM_API_KEY:
        raise RuntimeError(
            "No LLM_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY found. Configure root .env first."
        )
    kwargs: dict[str, Any] = {"api_key": LLM_API_KEY}
    if LLM_BASE_URL:
        kwargs["base_url"] = LLM_BASE_URL
    return OpenAI(**kwargs)


def _vlm_create(client: OpenAI, **kwargs: Any) -> tuple[Any, str]:
    models = [VLM_MODEL] + [m for m in AGENT_FALLBACK_MODELS if m != VLM_MODEL]
    last_exc: Exception | None = None
    for mod in models:
        for attempt in range(3):
            try:
                return client.chat.completions.create(model=mod, **kwargs), mod
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "429" in msg or "quota" in msg or "rate" in msg:
                    # If daily quota exhausted on this model, try next fallback model
                    if "perday" in msg or "free_tier_requests" in msg:
                        break
                    time.sleep(2.0 ** attempt)
                else:
                    time.sleep(1.5)
    raise RuntimeError(f"VLM failed across models {models}: {last_exc}")


def index_image(client: OpenAI, rel_path: str, img_path: Path, ad_meta: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    with Image.open(img_path) as im:
        b64 = _encode_pil_jpeg(im, max_width=768, quality=85)

    copy_ctx = "\n".join(
        f"- {a['ad_id']} ({a['brand']}, {a['ad_source']}): copy={a['ad_copy']!r}, cta={a['cta']!r}"
        for a in ad_meta
    ) or "No linked ad copy."

    prompt = (
        "Inspect this marketing ad image carefully and return STRICT JSON with these keys:\n"
        "- summary: concise 1-2 sentence description of the visual.\n"
        "- main_subjects: list of key products, people, or objects shown.\n"
        "- item_count: integer or short phrase describing how many featured products/cups/items appear.\n"
        "- on_screen_text: exact text/prices/offers/disclaimers visible inside the image (list of strings).\n"
        "- cta_badge: any call-to-action button or badge visible in the image (or null).\n"
        "- language: language(s) of any text inside the image.\n"
        "- setting_background: description of setting, colors, lighting, and framing.\n"
        "- visual_copy_notes: any notable alignment or mismatch with the linked ad copy/CTA below.\n\n"
        f"Linked ads:\n{copy_ctx}"
    )

    resp, used_model = _vlm_create(
        client,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
        temperature=0.0,
    )
    data = json.loads(resp.choices[0].message.content)
    in_tok, out_tok = extract_usage_tokens(resp)
    usage = {
        "model": used_model,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
    }
    return data, usage


def index_video_from_extracted(
    client: OpenAI,
    rel_path: str,
    extracted: dict[str, Any],
    ad_meta: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, int]]:
    seg_windows: list[dict[str, int]] = []
    for a in ad_meta:
        for s in a.get("video_segments", []):
            if s not in seg_windows:
                seg_windows.append(s)

    copy_ctx = "\n".join(
        f"- {a['ad_id']} ({a['brand']}, {a['ad_source']}): copy={a['ad_copy']!r}, cta={a['cta']!r}"
        for a in ad_meta
    ) or "No linked ad copy."

    seg_txt = ", ".join(
        f"{s['start_ms']/1000:.1f}s-{s['end_ms']/1000:.1f}s" for s in seg_windows
    ) or "none"

    prompt = (
        f"Analyze this {extracted['duration_sec']}s marketing video using the timestamped keyframes and audio transcript.\n"
        f"Tracked metric segment windows: {seg_txt}\n"
        f"Audio transcript: {json.dumps(extracted['transcript'], ensure_ascii=False)}\n"
        f"Linked ads:\n{copy_ctx}\n\n"
        "Return STRICT JSON with:\n"
        "- summary: 1-2 sentence overview of the video narrative.\n"
        "- opening_shot: exact visual/text/audio in the first 0-3 seconds.\n"
        "- product_demo_timestamp: timestamp range (e.g. '00:03-00:05') when the core product/app/offer demo appears, or null.\n"
        "- cta_timestamp: timestamp range when the CTA or end-card appears, or null.\n"
        "- language: spoken and on-screen language(s).\n"
        "- timeline: list of objects {start_sec, end_sec, visual, on_screen_text, audio_summary} covering every key scene and tracked segment window.\n"
        "- visual_copy_notes: notable hooks, late reveals, or alignment with ad copy."
    )

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for fr in extracted["frames"]:
        content.append({"type": "text", "text": f"[Frame at {fr['timestamp_sec']}s ({fr['timestamp_label']})]"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{fr['b64']}"}})

    resp, used_model = _vlm_create(
        client,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": content}],
        temperature=0.0,
    )
    data = json.loads(resp.choices[0].message.content)
    data["duration_sec"] = extracted["duration_sec"]
    data["transcript"] = extracted["transcript"]
    data["tracked_segment_windows"] = seg_windows
    in_tok, out_tok = extract_usage_tokens(resp)
    usage = {
        "model": used_model,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
    }
    return data, usage


def run_indexer(extract_only: bool = False, limit: int | None = None) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ad_meta_map = _load_ad_metadata()

    media_files = sorted(
        p
        for p in (Path(x) for x in glob.glob(str(DATASET_DIR / "media" / "**" / "*"), recursive=True))
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".mp4"}
    )
    if limit is not None:
        media_files = media_files[:limit]

    existing: dict[str, Any] = {}
    if MEDIA_INDEX_PATH.exists():
        existing = json.loads(MEDIA_INDEX_PATH.read_text(encoding="utf-8"))

    usage_log = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "model": VLM_MODEL, "cost_usd": 0.0}
    if USAGE_PATH.exists():
        usage_log = json.loads(USAGE_PATH.read_text(encoding="utf-8"))

    from faster_whisper import WhisperModel

    whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")

    if extract_only:
        vids = [p for p in media_files if p.suffix.lower() == ".mp4"]
        for p in vids[:3]:
            rel = p.relative_to(DATASET_DIR).as_posix()
            segs = []
            for a in ad_meta_map.get(rel, []):
                segs.extend(a.get("video_segments", []))
            res = extract_video_frames_and_audio(p, segs, whisper_model)
            print(f"[extract-only] {rel}: dur={res['duration_sec']}s frames={len(res['frames'])} transcript={res['transcript']}")
        return

    client = _make_client()
    pending_files = [
        p for p in media_files
        if not (p.relative_to(DATASET_DIR).as_posix() in existing and not existing[p.relative_to(DATASET_DIR).as_posix()].get("error"))
    ]
    print(f"Indexing {len(pending_files)} remaining media files (already cached: {len(existing)})...", flush=True)
    lock = threading.Lock()

    def _process_one(idx: int, p: Path) -> None:
        rel = p.relative_to(DATASET_DIR).as_posix()
        meta = ad_meta_map.get(rel, [])
        for attempt in range(4):
            try:
                if p.suffix.lower() == ".mp4":
                    # WhisperModel on CPU isn't thread-safe across concurrent calls; serialize whisper part
                    with lock:
                        seg_windows = []
                        for a in meta:
                            for s in a.get("video_segments", []):
                                if s not in seg_windows:
                                    seg_windows.append(s)
                        extracted = extract_video_frames_and_audio(p, seg_windows, whisper_model)
                    info, u = index_video_from_extracted(client, rel, extracted, meta)
                    kind = "video"
                else:
                    info, u = index_image(client, rel, p, meta)
                    kind = "image"

                with lock:
                    existing[rel] = {"media_path": rel, "type": kind, "analysis": info}
                    usage_log["calls"] += 1
                    usage_log["input_tokens"] += u["input_tokens"]
                    usage_log["output_tokens"] += u["output_tokens"]
                    used_m = u.get("model", VLM_MODEL)
                    usage_log["model"] = used_m
                    usage_log["cost_usd"] = round(
                        usage_log["cost_usd"] + estimate_cost_usd(used_m, u["input_tokens"], u["output_tokens"]), 6
                    )
                    MEDIA_INDEX_PATH.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
                    USAGE_PATH.write_text(json.dumps(usage_log, indent=2), encoding="utf-8")
                    print(f"[{idx}/{len(pending_files)}] Indexed {rel} ({kind}, {used_m}) | tokens +{u['input_tokens']}/{u['output_tokens']}", flush=True)
                return
            except Exception as exc:
                if attempt == 3:
                    print(f"[{idx}/{len(pending_files)}] ERROR {rel}: {exc}", flush=True)
                else:
                    time.sleep(2.0 ** attempt)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_process_one, idx, p) for idx, p in enumerate(pending_files, 1)]
        for fut in as_completed(futs):
            fut.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-index dataset/media/ with VLM and faster-whisper.")
    parser.add_argument("--extract-only", action="store_true", help="Test local video/audio extraction without LLM calls.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of files to index.")
    args = parser.parse_args()
    run_indexer(extract_only=args.extract_only, limit=args.limit)
