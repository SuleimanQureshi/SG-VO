#!/usr/bin/env python
"""Download KITTI Raw drives one at a time, extract images + oxts (not velodyne), delete zip.

Idempotent — drives with a `.done` marker are skipped on rerun. Run with --jobs to parallelise
download / extract (sequential is ~3 MB/s per IP on this network; small wins from 2-3 in parallel).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

S3 = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
KEEP_PREFIXES = ("image_02/data/", "image_03/data/", "oxts/data/")


def fetch_zip(drive: str, tmp_path: Path, max_attempts: int = 5) -> int:
    url = f"{S3}/{drive}/{drive}_sync.zip"
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        if tmp_path.exists():
            tmp_path.unlink()
        r = subprocess.run(
            ["curl", "-sS", "--retry", "5", "--retry-delay", "10",
             "--retry-all-errors", "--connect-timeout", "30",
             "-o", str(tmp_path), url],
            capture_output=True, text=True,
        )
        if r.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
            return tmp_path.stat().st_size
        last_err = r.stderr.strip() or f"exit {r.returncode}"
        wait = min(60, 10 * attempt)
        print(f"  retry {drive} (attempt {attempt}/{max_attempts}, wait {wait}s): {last_err}", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"curl failed for {drive} after {max_attempts} attempts: {last_err}")


def extract_selective(zip_path: Path, drive: str, dst_root: Path) -> int:
    date = "_".join(drive.split("_")[:3])
    out_drive_dir = dst_root / date / f"{drive}_sync"
    out_drive_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split("/")
            if len(parts) < 3:
                continue
            inner = "/".join(parts[2:])
            if not any(inner.startswith(p) for p in KEEP_PREFIXES):
                continue
            target = out_drive_dir / inner
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            n += 1
    (out_drive_dir / ".done").touch()
    return n


def process_drive(drive: str, dst_root: Path, tmp_root: Path) -> str:
    date = "_".join(drive.split("_")[:3])
    out_drive_dir = dst_root / date / f"{drive}_sync"
    if (out_drive_dir / ".done").is_file():
        print(f"  skip {drive} (already done)", flush=True)
        return "skip"
    tmp_zip = tmp_root / f"{drive}.zip"
    if tmp_zip.exists():
        tmp_zip.unlink()
    t0 = time.time()
    try:
        size = fetch_zip(drive, tmp_zip)
        t_dl = time.time() - t0
        n_files = extract_selective(tmp_zip, drive, dst_root)
        t_ex = time.time() - t0 - t_dl
        print(
            f"  ok {drive}: dl {size/1e6:.0f} MB in {t_dl:.0f}s ({size/1e6/max(t_dl,0.1):.1f} MB/s), "
            f"extracted {n_files} files in {t_ex:.0f}s",
            flush=True,
        )
        return "ok"
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--tmp", default="/tmp/kitti_zips")
    ap.add_argument("--jobs", type=int, default=2, help="parallel drives (2-3 useful, more throttled)")
    args = ap.parse_args()

    drives = [d.strip() for d in Path(args.list).read_text().splitlines() if d.strip()]
    dst = Path(args.dst)
    tmp = Path(args.tmp)
    dst.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)

    print(f"=> {len(drives)} drives; dst={dst} jobs={args.jobs}", flush=True)
    t_start = time.time()
    ok = skip = err = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(process_drive, d, dst, tmp): d for d in drives}
        for i, fut in enumerate(as_completed(futures), 1):
            drive = futures[fut]
            try:
                r = fut.result()
                if r == "ok": ok += 1
                else: skip += 1
            except Exception as e:
                err += 1
                print(f"  ERR {drive}: {e}", flush=True)
            print(f"  [{i}/{len(drives)}] elapsed {(time.time()-t_start)/60:.1f} min  ok={ok} skip={skip} err={err}", flush=True)
    print(f"\nTotal time: {(time.time()-t_start)/60:.1f} min  ok={ok} skip={skip} err={err}", flush=True)
    sys.exit(0 if err == 0 else 1)


if __name__ == "__main__":
    main()
