#!/usr/bin/env python3
"""Convert a text/CSV access log into the simulator's trace format (uint64 keys).

  python3 python/convert_trace.py access.log out.bin                  # one key per line
  python3 python/convert_trace.py trace.csv out.bin --column 1 --delimiter ,   # key in column 1
  python3 python/convert_trace.py trace.csv out.bin --column 4 --delimiter , --skip-header

Non-numeric keys (URLs, block ids as strings) are hashed to 64 bits (blake2b), so any
identifier works. For unit-size objects only; request sizes are ignored.
Real traces worth trying: MSR Cambridge block I/O (SNIA IOTTA), Wikipedia CDN (Wikimedia
analytics), Twitter cache traces (OSDI'20). None are bundled -- run them on your own data.
"""
import argparse
import hashlib

import numpy as np


def to_key(tok: str) -> int:
    try:
        return int(tok) & 0xFFFFFFFFFFFFFFFF
    except ValueError:
        return int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--column", type=int, default=0)
    ap.add_argument("--delimiter", default=None, help="default: any whitespace")
    ap.add_argument("--skip-header", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="stop after N accesses (0 = all)")
    args = ap.parse_args()

    keys = []
    with open(args.src, errors="replace") as f:
        if args.skip_header:
            next(f, None)
        for line in f:
            parts = line.rstrip("\n").split(args.delimiter)
            if args.column < len(parts) and parts[args.column].strip():
                keys.append(to_key(parts[args.column].strip()))
                if args.limit and len(keys) >= args.limit:
                    break
    arr = np.asarray(keys, dtype="<u8")
    arr.tofile(args.dst)
    print(f"{args.dst}: {len(arr)} accesses, {len(np.unique(arr))} unique objects")


if __name__ == "__main__":
    main()
