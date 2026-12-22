#!/usr/bin/env python
"""Robust, resumable downloader for ERP CORE BIDS-Compatible Raw Files
(OSF component 9f5w7). Replaces `osf clone`, which dies on transient OSF
500s. Skips files already present with the correct size, retries 5xx/429
with exponential backoff, streams to .part then renames, and writes the
provenance log the preregistration requires (items 7, 8, 22).

Usage:
    python osf_fetch.py /projects/swannlab/sparmi/erpcore [--dry-run]
Rerun as many times as needed; completed files are never re-downloaded.
"""
import argparse
import hashlib
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

NODE = "9f5w7"
BASE = f"https://files.osf.io/v1/resources/{NODE}/providers/osfstorage"
ROOT_NAME = "ERP_CORE_BIDS_Raw_Files"


def make_session():
    s = requests.Session()
    retry = Retry(total=8, connect=8, read=8, backoff_factor=2.0,
                  status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=True)
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers["User-Agent"] = "erpcore-supramodal-prereg-fetch/1.0"
    return s


def list_folder(s, path, tries=6):
    for attempt in range(tries):
        try:
            r = s.get(f"{BASE}{path}?meta=", timeout=120)
            r.raise_for_status()
            return r.json()["data"]
        except Exception as e:
            wait = min(120, 5 * 2 ** attempt)
            print(f"  listing {path} failed ({e}); retry in {wait}s",
                  flush=True)
            time.sleep(wait)
    raise RuntimeError(f"listing failed after {tries} tries: {path}")


def walk(s, path, out):
    from concurrent.futures import ThreadPoolExecutor
    folders = [path]
    with ThreadPoolExecutor(max_workers=8) as ex:
        while folders:
            batch, folders = folders[:16], folders[16:]
            for entries in ex.map(lambda p: list_folder(s, p), batch):
                for d in entries:
                    a = d["attributes"]
                    if a["kind"] == "folder":
                        folders.append(a["path"])
                    else:
                        out.append(a)
    out.sort(key=lambda a: a["materialized"])
    return out


def download(s, attr, dest, tries=6):
    rel = attr["materialized"].split(f"/{ROOT_NAME}/", 1)[-1]
    local = dest / rel
    size = int(attr.get("size") or 0)
    if local.exists() and local.stat().st_size == size:
        return "skip", rel, size
    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_suffix(local.suffix + ".part")
    for attempt in range(tries):
        try:
            with s.get(f"{BASE}{attr['path']}", stream=True,
                       timeout=300) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            if size and part.stat().st_size != size:
                raise IOError(f"size mismatch {part.stat().st_size}!={size}")
            part.rename(local)
            return "fetched", rel, size
        except Exception as e:
            wait = min(180, 5 * 2 ** attempt)
            print(f"  {rel} failed ({e}); retry in {wait}s", flush=True)
            time.sleep(wait)
    return "FAILED", rel, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dest_root")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    dest_root = Path(args.dest_root)
    dest = dest_root / ROOT_NAME
    s = make_session()

    print("walking remote tree ...", flush=True)
    top = list_folder(s, "/")
    root = next(d for d in top
                if d["attributes"]["name"] == ROOT_NAME)["attributes"]
    files = walk(s, root["path"], [])
    total = sum(int(f.get("size") or 0) for f in files)
    print(f"remote: {len(files)} files, {total/1e9:.2f} GB", flush=True)
    if args.dry_run:
        return

    from concurrent.futures import ThreadPoolExecutor, as_completed
    counts = {"skip": 0, "fetched": 0, "FAILED": 0}
    failed = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download, s, a, dest): a for a in files}
        for i, fut in enumerate(as_completed(futs), 1):
            status, rel, size = fut.result()
            counts[status] += 1
            if status == "FAILED":
                failed.append(rel)
            if status == "fetched" or i % 200 == 0:
                print(f"[{i}/{len(files)}] {status} {rel}", flush=True)

    print(f"done: {counts}", flush=True)
    if failed:
        print("FAILED files (rerun this script to retry):")
        for f in failed:
            print("  ", f)
        sys.exit(1)

    print("writing checksum log ...", flush=True)
    log = dest_root / "download_log.csv"
    with open(log, "w") as f:
        f.write("file,sha256,bytes\n")
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                f.write(f"{p.relative_to(dest_root)},{h},{p.stat().st_size}\n")
    prov = dest_root / "DOWNLOAD_PROVENANCE.txt"
    n_subs = len(list(dest.glob("sub-*")))
    prov.write_text(
        f"dataset: ERP CORE, BIDS-Compatible Raw Files\n"
        f"source: https://osf.io/{NODE}/ (component of https://osf.io/thsqg/,"
        f" doi 10.18115/D5JW4R)\n"
        f"license: CC BY-SA 4.0 (per erpinfo.org)\n"
        f"downloaded: {datetime.now(timezone.utc).isoformat()}"
        f" on {socket.gethostname()}\n"
        f"tool: osf_fetch.py (requests, retry/resume)\n"
        f"subjects: {n_subs}\nfiles: {len(files)},"
        f" checksums in download_log.csv\n"
        f"preregistration: frozen before this download (items 7, 8, 22)\n")
    print(prov.read_text())
    print("Commit download_log.csv and DOWNLOAD_PROVENANCE.txt to the repo.")


if __name__ == "__main__":
    main()
