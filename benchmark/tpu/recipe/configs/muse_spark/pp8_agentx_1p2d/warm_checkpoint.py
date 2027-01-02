"""Read a mounted safetensors snapshot once per host before starting SGLang."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RANGE_BYTES = 64 * 1024**2
READ_BYTES = 8 * 1024**2
WORKERS = 32
READERS_PER_FILE = 8


def shards(directory: Path) -> list[Path]:
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        names = set(json.loads(index.read_bytes())["weight_map"].values())
        if any(Path(n).name != n or not n.endswith(".safetensors") for n in names):
            raise ValueError("Expected shard basenames in the safetensors index")
        files = sorted(directory / n for n in names)
    else:
        files = sorted(directory.glob("*.safetensors"))
    if not files or any(not f.is_file() or not f.stat().st_size for f in files):
        raise ValueError(f"Missing or empty safetensors files under {directory}")
    return files


def read_range(path: Path, offset: int, length: int) -> int:
    with path.open("rb", buffering=0) as stream:
        stream.seek(offset)
        left = length
        while left:
            count = len(stream.read(min(READ_BYTES, left)))
            if not count:
                raise EOFError(f"Short read of {path.name} at {offset + length - left}")
            left -= count
    return length


def warm(directory: Path) -> int:
    files = [(f, f.stat().st_size) for f in shards(directory)]
    total = sum(size for _, size in files)
    # Spread concurrent reads across shards. At the tail of the snapshot,
    # a single large shard can use the same pool of readers.
    start = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=min(WORKERS, READERS_PER_FILE * len(files)))
    done = 0
    try:
        futures = [
            pool.submit(read_range, path, offset, min(RANGE_BYTES, size - offset))
            for offset in range(0, max(n for _, n in files), RANGE_BYTES)
            for path, size in files
            if offset < size
        ]
        last = start
        for result in as_completed(futures):
            done += result.result()
            now = time.monotonic()
            if now - last >= 30 or done == total:
                print(
                    f"Warm {len(files)} shards: {done}/{total} bytes in {now - start:.2f}s",
                    file=sys.stderr,
                    flush=True,
                )
                last = now
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if done != total:
        raise RuntimeError("Incomplete checkpoint read")
    return done


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    for directory in parser.parse_args().directories:
        warm(directory)
