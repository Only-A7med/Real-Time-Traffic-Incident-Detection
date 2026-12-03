"""Resumable, parallel HTTP range download with checksum verification.

Zenodo throttles each connection, so the file is split into fixed chunks that are
fetched by several workers at once. Each chunk lives in its own part file, which makes
the download restartable at any point: rerunning the script only fetches what is
missing. Uses the standard library only so it can run before the project environment
exists.

Example:
    python scripts/data/download_ranged.py URL OUTPUT --size 9903928933 --md5 7c95...
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BLOCK = 1 << 20


def remote_size(url: str) -> int:
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content_range = response.headers.get("Content-Range", "")
        if response.status != 206 or "/" not in content_range:
            raise RuntimeError("server does not support range requests")
        return int(content_range.rsplit("/", 1)[1])


def fetch_chunk(url: str, part: Path, start: int, end: int, retries: int, progress: dict) -> None:
    expected = end - start + 1
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == expected:
            return
        if have > expected:
            part.unlink()
            have = 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, part.open("ab") as out:
                if response.status != 206:
                    raise RuntimeError(f"expected 206, got {response.status}")
                while block := response.read(BLOCK):
                    out.write(block)
                    with progress["lock"]:
                        progress["bytes"] += len(block)
        except Exception as error:  # network errors are expected; retry with backoff
            print(f"{part.name}: attempt {attempt} failed: {error}", flush=True)
            time.sleep(min(60, 2**attempt))
    if not part.exists() or part.stat().st_size != expected:
        raise RuntimeError(f"{part.name} incomplete after {retries} attempts")


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while block := handle.read(16 * BLOCK):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, help="expected size in bytes")
    parser.add_argument("--md5", help="expected MD5 hex digest")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-mb", type=int, default=128)
    parser.add_argument("--retries", type=int, default=20)
    args = parser.parse_args()

    output: Path = args.output
    if output.exists() and args.size and output.stat().st_size == args.size:
        print(f"{output} already complete", flush=True)
    else:
        size = args.size or remote_size(args.url)
        parts_dir = output.with_name(output.name + ".parts")
        parts_dir.mkdir(parents=True, exist_ok=True)
        chunk = args.chunk_mb * BLOCK
        ranges = [(i, s, min(s + chunk, size) - 1) for i, s in enumerate(range(0, size, chunk))]
        parts = [parts_dir / f"{i:05d}.part" for i, _, _ in ranges]
        done = sum(p.stat().st_size for p in parts if p.exists())
        progress = {"bytes": done, "lock": threading.Lock()}
        print(f"{len(ranges)} chunks, {done / 1e9:.2f} of {size / 1e9:.2f} GB present", flush=True)

        stop = threading.Event()

        def report() -> None:
            last, last_t = progress["bytes"], time.time()
            while not stop.wait(30):
                now_b, now_t = progress["bytes"], time.time()
                rate = (now_b - last) / (now_t - last_t) / 1e6
                print(f"{now_b / 1e9:.2f}/{size / 1e9:.2f} GB, {rate:.1f} MB/s", flush=True)
                last, last_t = now_b, now_t

        reporter = threading.Thread(target=report, daemon=True)
        reporter.start()
        with ThreadPoolExecutor(args.workers) as pool:
            futures = [
                pool.submit(fetch_chunk, args.url, parts[i], s, e, args.retries, progress)
                for i, s, e in ranges
            ]
            for future in as_completed(futures):
                future.result()
        stop.set()

        tmp = output.with_name(output.name + ".joining")
        with tmp.open("wb") as out:
            for part in parts:
                with part.open("rb") as handle:
                    shutil.copyfileobj(handle, out, 16 * BLOCK)
        if tmp.stat().st_size != size:
            raise RuntimeError(f"joined size {tmp.stat().st_size} != {size}")
        tmp.replace(output)
        shutil.rmtree(parts_dir)

    if args.md5:
        actual = md5_of(output)
        if actual != args.md5.lower():
            print(f"MD5 mismatch: {actual} != {args.md5}", flush=True)
            return 1
        print(f"MD5 verified: {actual}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
