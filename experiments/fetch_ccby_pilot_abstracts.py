"""Fetch PubMed titles and abstracts for locked CC-BY benchmark pools.

Standalone standard-library client for NCBI E-utilities (`efetch.fcgi`): zero external
CLI wrappers, zero hardcoded machine paths, and zero copyrighted abstract text committed
to git. Downloaded titles/abstracts are stored strictly in gitignored `data/`.

Respects NCBI rate limits (~3 req/sec without an API key, ~8 req/sec with
`NCBI_API_KEY` or `--api-key`), resumes cleanly if interrupted, and reports both
total records retrieved and how many records carry a non-empty abstract.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, List, Sequence

from evidence_aperture.benchmark import load_benchmark_manifest, load_pool_pmids

EUTILS_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
EUTILS_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"


def parse_pubmed_xml_articles(xml_bytes: bytes) -> Dict[str, dict]:
    """Parse NCBI EFetch PubMed XML into `{pmid: {title, abstract, journal, pubdate, doi}}`."""
    root = ET.fromstring(xml_bytes)
    out: Dict[str, dict] = {}
    for art in root.findall(".//PubmedArticle"):
        pmid_el = art.find("./MedlineCitation/PMID")
        if pmid_el is None or not pmid_el.text:
            continue
        pmid = pmid_el.text.strip()
        title_el = art.find(".//Article/ArticleTitle")
        title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""

        abs_parts: List[str] = []
        for ab in art.findall(".//Article/Abstract/AbstractText"):
            label = (ab.attrib.get("Label") or "").strip()
            txt = " ".join("".join(ab.itertext()).split())
            if txt:
                abs_parts.append(f"{label}: {txt}" if label else txt)
        abstract = "\n".join(abs_parts)

        j_el = art.find(".//Article/Journal/Title")
        journal = " ".join("".join(j_el.itertext()).split()) if j_el is not None else ""

        pubdate_parts: List[str] = []
        pd_el = art.find(".//Article/Journal/JournalIssue/PubDate")
        if pd_el is not None:
            for tag in ("Year", "Month", "Day", "MedlineDate"):
                el = pd_el.find(tag)
                if el is not None and el.text:
                    pubdate_parts.append(el.text.strip())
                    if tag == "MedlineDate":
                        break
        pubdate = " ".join(pubdate_parts)

        doi = ""
        for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if aid.attrib.get("IdType") == "doi" and aid.text:
                doi = aid.text.strip()
                break

        out[pmid] = {
            "title": title,
            "abstract": abstract,
            "journal": journal,
            "pubdate": pubdate,
            "doi": doi,
        }
    for bart in root.findall(".//PubmedBookArticle"):
        pmid_el = bart.find("./BookDocument/PMID")
        if pmid_el is None or not pmid_el.text:
            continue
        pmid = pmid_el.text.strip()
        title_el = bart.find(".//BookDocument/ArticleTitle")
        if title_el is None:
            title_el = bart.find(".//BookDocument/Book/BookTitle")
        title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
        abs_parts = [
            " ".join("".join(ab.itertext()).split())
            for ab in bart.findall(".//BookDocument/Abstract/AbstractText")
            if "".join(ab.itertext()).strip()
        ]
        out[pmid] = {
            "title": title,
            "abstract": "\n".join(abs_parts),
            "journal": "NCBI Bookshelf",
            "pubdate": (bart.findtext(".//BookDocument/Book/PubDate/Year") or "").strip(),
            "doi": "",
        }
    return out


def fetch_pmids_batch(
    pmids: Sequence[str],
    *,
    api_key: str = "",
    email: str = "",
    tool: str = "evidence-aperture",
    timeout: int = 60,
) -> Dict[str, dict]:
    """Fetch a batch of up to 200 PubMed records via NCBI EFetch POST."""
    params = {
        "db": "pubmed",
        "retmode": "xml",
        "tool": tool,
        "id": ",".join(str(p).strip() for p in pmids if str(p).strip()),
    }
    if api_key:
        params["api_key"] = api_key
    if email:
        params["email"] = email
    data = urllib.parse.urlencode(params).encode("utf-8")
    req = urllib.request.Request(
        EUTILS_EFETCH,
        data=data,
        headers={"User-Agent": f"{tool}/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return parse_pubmed_xml_articles(raw)


def esearch_pubmed(
    query: str,
    *,
    api_key: str = "",
    email: str = "",
    tool: str = "evidence-aperture",
    timeout: int = 60,
    retmax: int = 10000,
) -> List[str]:
    """Run an NCBI ESearch query on PubMed and return all matching PMIDs."""
    all_ids: List[str] = []
    retstart = 0
    while True:
        params = {
            "db": "pubmed",
            "retmode": "json",
            "tool": tool,
            "term": query,
            "retmax": str(retmax),
            "retstart": str(retstart),
        }
        if api_key:
            params["api_key"] = api_key
        if email:
            params["email"] = email
        data = urllib.parse.urlencode(params).encode("utf-8")
        req = urllib.request.Request(
            EUTILS_ESEARCH,
            data=data,
            headers={"User-Agent": f"{tool}/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        res = payload.get("esearchresult", {})
        ids = [str(x).strip() for x in res.get("idlist", []) if str(x).strip()]
        total = int(res.get("count", 0))
        all_ids.extend(ids)
        if not ids or len(all_ids) >= total:
            break
        retstart += len(ids)
        time.sleep(0.15 if api_key else 0.4)
    return sorted(set(all_ids), key=lambda s: (len(s), s))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch PubMed titles & abstracts for locked CC-BY benchmark pools via NCBI E-utilities."
    )
    parser.add_argument(
        "--benchmark-dir",
        type=pathlib.Path,
        default=pathlib.Path("benchmarks/ccby_v1"),
    )
    parser.add_argument(
        "--cache-file",
        type=pathlib.Path,
        default=pathlib.Path("data/ccby_v1_cache/pubmed_records.json"),
    )
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--api-key", default=os.environ.get("NCBI_API_KEY", ""))
    parser.add_argument("--email", default=os.environ.get("NCBI_EMAIL", ""))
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

    sleep_s = 0.14 if args.api_key else 0.40
    for batch_num, batch_idx in enumerate(range(0, len(missing), args.batch_size), start=1):
        chunk = missing[batch_idx : batch_idx + args.batch_size]
        rows = None
        for attempt in range(1, 5):
            try:
                rows = fetch_pmids_batch(chunk, api_key=args.api_key, email=args.email)
                break
            except (urllib.error.URLError, TimeoutError, ET.ParseError) as exc:
                print(
                    f"  Batch {batch_idx} attempt {attempt} failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(1.5 * attempt)

        if rows is None:
            print(f"Stopping at batch {batch_idx} after 4 failed attempts.", file=sys.stderr)
            sys.exit(1)

        cache.update(rows)
        done = min(batch_idx + args.batch_size, len(missing))
        if batch_num % 5 == 0 or done == len(missing):
            args.cache_file.write_text(json.dumps(cache), encoding="utf-8")
            print(f"  Progress: {done}/{len(missing)} fetched -> cache size {len(cache)}", flush=True)
        time.sleep(sleep_s)

    n_in_cache = sum(1 for p in all_pmids if p in cache)
    n_with_abs = sum(1 for p in all_pmids if p in cache and (cache[p].get("abstract") or "").strip())
    n_no_abs = n_in_cache - n_with_abs
    print(
        f"Summary: {n_in_cache}/{len(all_pmids)} PubMed records retrieved "
        f"({n_with_abs} with abstract, {n_no_abs} without abstract)."
    )


if __name__ == "__main__":
    main()
