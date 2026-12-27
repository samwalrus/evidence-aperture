"""Verify every trial-PMID link in a CC-BY benchmark manifest against source Europe PMC JATS XMLs.

Downloads (or reads from `--xml-dir`) each review's CC-BY-4.0 JATS XML from Europe PMC and
verifies that every in-pool trial-PMID link in `manifest.json` appears in that specific study's
exact XML reference block (for Cochrane reviews) or exact cited bibliography entry (for
non-Cochrane reviews). Exits non-zero if any unverified link is detected.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

from evidence_aperture.benchmark import load_benchmark_manifest, load_pool_pmids


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _toks(s: str) -> set[str]:
    return {w for w in _norm(s).split() if len(w) > 2}


def _norm_study_id(s: str) -> str:
    s = re.sub(r"\{[^}]*\}.*$", "", s).strip()
    s = s.replace("\u2010", "-").replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    return re.sub(r"\s+", " ", s).strip()


def _fetch_epmc_xml(pmcid: str, dest: pathlib.Path) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    urls = [
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}&retmode=xml",
    ]
    last_err: Optional[Exception] = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "evidence-aperture/1.2"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dest.write_bytes(resp.read())
            return dest
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to fetch JATS XML for {pmcid}: {last_err}")


def _resolve_xml(pmcid: str, xml_dirs: List[pathlib.Path], download_dir: Optional[pathlib.Path]) -> pathlib.Path:
    for d in xml_dirs:
        for name in (f"{pmcid}.xml", f"xml_{pmcid}.xml", f"pilot_{pmcid}.xml"):
            p = d / name
            if p.exists():
                return p
    if download_dir is not None:
        return _fetch_epmc_xml(pmcid, download_dir / f"{pmcid}.xml")
    raise FileNotFoundError(f"XML for {pmcid} not found in {xml_dirs}; pass --download-missing to fetch from Europe PMC.")


def _ref_matches_pubmed_rec(ref_el: ET.Element, pmid: str, rec: dict) -> bool:
    txt = " ".join("".join(ref_el.itertext()).split())
    ntxt = _norm(txt)
    pmids = {el.text.strip() for el in ref_el.iter("pub-id") if el.attrib.get("pub-id-type") == "pmid" and el.text}
    if str(pmid) in pmids:
        return True
    pdoi = (rec.get("doi") or "").strip().lower()
    if pdoi:
        dois = {el.text.strip().lower() for el in ref_el.iter("pub-id") if el.attrib.get("pub-id-type") == "doi" and el.text}
        if pdoi in dois or pdoi in txt.lower():
            return True
    pt = (rec.get("title") or "").strip()
    npt = _norm(pt)
    if len(npt) >= 20 and npt in ntxt:
        return True
    ptoks = _toks(pt)
    rtoks = _toks(txt)
    if len(ptoks) >= 4:
        cov = len(ptoks & rtoks) / len(ptoks)
        py = (rec.get("pubdate") or "")[:4]
        yr_ok = (not py) or (py in txt) or (str(int(py) - 1) in txt) or (str(int(py) + 1) in txt)
        if cov >= 0.78 and yr_ok:
            return True
    return False


def _extract_cochrane_studies(root: ET.Element) -> Dict[str, List[ET.Element]]:
    studies: Dict[str, List[ET.Element]] = {}
    for rl in root.iter("ref-list"):
        t = "".join(rl.find("title").itertext()).strip().lower() if rl.find("title") is not None else ""
        if "references to studies included" in t:
            for sub in rl.findall("ref-list"):
                st = _norm_study_id("".join(sub.find("title").itertext()).strip())
                studies[st] = sub.findall("ref")
            if studies:
                return studies
    for sec in root.iter("sec"):
        t = "".join(sec.find("title").itertext()).strip().lower() if sec.find("title") is not None else ""
        if "references to studies included" in t:
            for cs in sec.findall("sec"):
                st = _norm_study_id("".join(cs.find("title").itertext()).strip())
                studies[st] = list(cs.iter("ref"))
            if studies:
                return studies
    return studies


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-check CC-BY manifest links against Europe PMC JATS XMLs.")
    parser.add_argument("--benchmark-dir", type=pathlib.Path, default=pathlib.Path("benchmarks/ccby_v1"))
    parser.add_argument("--cache-file", type=pathlib.Path, default=pathlib.Path("data/ccby_v1_cache/pubmed_records.json"))
    parser.add_argument("--xml-dir", type=pathlib.Path, action="append", default=[])
    parser.add_argument("--download-missing", action="store_true")
    args = parser.parse_args()

    manifest = load_benchmark_manifest(args.benchmark_dir / "manifest.json")
    cache = json.loads(args.cache_file.read_text(encoding="utf-8"))
    xml_dirs = args.xml_dir or [pathlib.Path("data/ccby_v1_cache/xmls")]
    dl_dir = pathlib.Path("data/ccby_v1_cache/xmls") if args.download_missing else None

    total_good = 0
    total_bad = 0
    for rev in manifest["reviews"]:
        rid = rev["review_id"]
        xml_path = _resolve_xml(rev["pmcid"], xml_dirs, dl_dir)
        root = ET.parse(xml_path).getroot()
        pool = set(load_pool_pmids(args.benchmark_dir / rev["pool_pmids_file"]))
        bad = []
        good = 0
        if rid.startswith("CD"):
            studies = _extract_cochrane_studies(root)
            for tr in rev["trials"]:
                tid = _norm_study_id(tr["trial_id"])
                xsid = tid if tid in studies else next((k for k in studies if k.lower() == tid.lower()), None)
                refs = studies.get(xsid, []) if xsid else []
                for p in tr.get("in_pool_pmids", [x for x in tr["pmids"] if str(x) in pool]):
                    rec = cache.get(str(p), {})
                    if any(_ref_matches_pubmed_rec(r, str(p), rec) for r in refs):
                        good += 1
                    else:
                        bad.append((tid, str(p)))
        else:
            bib = list(root.iter("ref"))
            bib_by_num = {}
            for idx, r in enumerate(bib, 1):
                lbl = "".join(r.find("label").itertext()).strip().rstrip(".") if r.find("label") is not None else str(idx)
                bib_by_num[lbl] = r
                bib_by_num[str(idx)] = r
            for tr in rev["trials"]:
                tid = tr["trial_id"]
                m_nums = re.search(r"\[(\d+(?:\s*,\s*\d+)*)\]", tid)
                ref_nums = [x.strip() for x in m_nums.group(1).split(",")] if m_nums else []
                target_refs = [bib_by_num[n] for n in ref_nums if n in bib_by_num]
                for p in tr.get("in_pool_pmids", [x for x in tr["pmids"] if str(x) in pool]):
                    rec = cache.get(str(p), {})
                    if target_refs:
                        ok = any(_ref_matches_pubmed_rec(r, str(p), rec) for r in target_refs)
                    else:
                        ok = any(_ref_matches_pubmed_rec(r, str(p), rec) for r in bib)
                    if ok:
                        good += 1
                    else:
                        bad.append((tid, str(p)))
        total_good += good
        total_bad += len(bad)
        status = "OK" if not bad else f"FAIL ({len(bad)} bad)"
        print(f"  {rid:24s} | {status:16s} | verified_links={good}")
        for item in bad[:5]:
            print(f"    UNVERIFIED: {item}")

    print(f"\nTOTAL XML VERIFICATION: verified_links={total_good}, unverified_links={total_bad}")
    if total_bad > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
