"""Fetch PubMed titles and abstracts for locked CC-BY pilot benchmark pools.

Stores downloaded abstracts strictly in gitignored `data/ccby_pilot_cache/pubmed_records.json`
so zero copyrighted abstract text is committed to git.

Uses the official `pubmed_api.py` rate-limited wrapper (`uv run ... fetch_article_abstracts`)
in batches of 200 PMIDs and resumes cleanly if interrupted.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time

from evidence_aperture.benchmark import load_benchmark_manifest, load_pool_pmids


DEFAULT_PUBMED_SCRIPT = pathlib.Path(
    "/Users/samneaves/.gemini/config/plugins/scientific-literature/skills/pubmed_database/scripts/pubmed_api.py"
)
DEFAULT_UV = pathlib.Path("/Users/samneaves/.local/bin/uv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch PubMed abstracts for CC-BY pilot benchmark pools.")
    parser.add_argument(
        "--benchmark-dir",
        type=pathlib.Path,
        default=pathlib.Path("benchmarks/ccby_pilot_v1"),
    )
    parser.add_argument(
        "--cache-file",
        type=pathlib.Path,
        default=pathlib.Path("data/ccby_pilot_cache/pubmed_records.json"),
    )
    parser.add_argument("--batch-size", type=int, default=150)
    parser.add_argument("--pubmed-script", type=pathlib.Path, default=DEFAULT_PUBMED_SCRIPT)
    parser.add_argument("--uv-bin", type=pathlib.Path, default=DEFAULT_UV)
    parser.add_argument("--review-ids", nargs="*", default=None, help="Optional subset of review_ids to fetch.")
    args = parser.parse_args()

    manifest = load_benchmark_manifest(args.benchmark_dir / "manifest.json")
    reviews = manifest["reviews"]
    if args.review_ids:
        wanted = set(args.review_ids)
        reviews = [r for r in reviews if r["review_id"] in wanted]

    all_pmids = set()
    for rev in reviews:
        pool_path = args.benchmark_dir / rev["pool_pmids_file"]
        all_pmids.update(load_pool_pmids(pool_path))
        for tr in rev["trials"]:
            for p in tr.get("pmids", []):
                if p:
                    all_pmids.add(str(p))

    args.cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    if args.cache_file.exists():
        cache = json.loads(args.cache_file.read_text(encoding="utf-8"))

    missing = sorted(all_pmids - set(cache.keys()), key=lambda s: (len(s), s))
    print(f"Total unique PMIDs needed: {len(all_pmids)} | Already cached: {len(cache)} | Missing: {len(missing)}")
    if not missing:
        return

    with tempfile.TemporaryDirectory(prefix="ccby_pubmed_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        for batch_num, batch_idx in enumerate(range(0, len(missing), args.batch_size), start=1):
            chunk = missing[batch_idx : batch_idx + args.batch_size]
            rows = None
            for attempt in range(1, 5):
                out_json = tmp / f"batch_{batch_idx}_try{attempt}.json"
                cmd = [
                    str(args.uv_bin),
                    "run",
                    str(args.pubmed_script),
                    str(out_json),
                    "fetch_article_abstracts",
                    ",".join(chunk),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode == 0 and out_json.exists():
                    parsed = json.loads(out_json.read_text(encoding="utf-8"))
                    if not (isinstance(parsed, dict) and "error" in parsed):
                        rows = parsed
                        break
                print(
                    f"  Batch {batch_idx} attempt {attempt} failed (rc={proc.returncode}): "
                    f"{(proc.stdout + proc.stderr).strip()[:200]}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(1.5 * attempt)

            if rows is None:
                print(f"Stopping at batch {batch_idx} after 4 failed attempts.", file=sys.stderr)
                break

            for row in rows:
                pmid = str(row.get("pmid") or "").strip()
                if pmid:
                    cache[pmid] = {
                        "title": row.get("title") or "",
                        "abstract": row.get("abstract") or "",
                        "journal": row.get("journal") or "",
                        "pubdate": row.get("pubdate") or "",
                        "doi": row.get("doi") or "",
                    }
            done = min(batch_idx + args.batch_size, len(missing))
            if batch_num % 5 == 0 or done == len(missing):
                args.cache_file.write_text(json.dumps(cache), encoding="utf-8")
                print(f"  Progress: {done}/{len(missing)} fetched -> cache size {len(cache)}", flush=True)
            time.sleep(0.4)

    args.cache_file.write_text(json.dumps(cache), encoding="utf-8")
    print(f"Done. Saved {len(cache)} records to {args.cache_file}")


if __name__ == "__main__":
    main()
