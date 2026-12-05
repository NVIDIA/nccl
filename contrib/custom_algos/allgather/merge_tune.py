#!/usr/bin/env python3
"""
merge_tune.py -- Pick the best (chunkBytes, ctas, threads) per
(kernel, gpd, D, sizeBytes) from a bench_tune output CSV, writing the minimal CSV
that main.cu consumes via --tune-csv.

Input CSV columns (bench_tune output):
    kernel, gpd, D, sizeBytes, chunkBytes, ctas, threads, status,
    algBwGBps, timeUs

Filter: status == 'PASS'. Group: (kernel, gpd, D, sizeBytes). Winner: max algBwGBps.

Output CSV columns (matches common.h::loadTuneCsv):
    kernel, gpd, D, sizeBytes, chunkBytes, ctas, threads

gpd = GPUs per domain, D = number of domains -- the tuned config is topology-
dependent, so both are part of the key. ctas/threads carry the winning launch
config so the `allgather` bench reproduces the tuned point instead of falling
back to its defaults.

Usage:
    python3 merge_tune.py --input tune.csv --output best.csv
"""

import argparse
import csv
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  required=True, help="bench_tune output CSV")
    ap.add_argument("--output", required=True, help="best-config CSV for --tune-csv")
    args = ap.parse_args()

    # Group rows by (kernel, gpd, D, sizeBytes); keep the highest-BW PASS row.
    best: dict[tuple[str, int, int, int], dict] = {}
    n_rows = n_pass = n_fail = 0

    with open(args.input, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_rows += 1
            if row.get("status", "PASS") != "PASS":
                n_fail += 1
                continue
            n_pass += 1
            key = (row["kernel"], int(row["gpd"]), int(row["D"]), int(row["sizeBytes"]))
            bw = float(row["algBwGBps"])
            if key not in best or bw > float(best[key]["algBwGBps"]):
                best[key] = row

    with open(args.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "gpd", "D", "sizeBytes", "chunkBytes", "ctas", "threads"])
        for (kernel, gpd, D, sizeBytes), row in sorted(best.items()):
            w.writerow([kernel, gpd, D, sizeBytes, row["chunkBytes"],
                        row.get("ctas", ""), row.get("threads", "")])

    print(f"merge_tune: {n_rows} rows ({n_pass} PASS, {n_fail} FAIL) -> "
          f"{len(best)} winners -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
