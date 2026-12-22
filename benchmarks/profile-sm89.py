"""Summarize one post-warmup request in each Nsight Systems SQLite export."""
import argparse
import csv
from pathlib import Path
import sqlite3


def profile(db, version, by_grid=False):
    # Each 60 s request returns exactly 48,000 * 60 FP32 samples.
    transfers = db.execute("""
        SELECT end FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE copyKind=2 AND bytes=11520000 ORDER BY start
    """).fetchall()
    if len(transfers) != 2:
        raise ValueError("expected --warmup 1 --runs 1 with --seconds 60")
    bounds = (transfers[0][0], transfers[1][0])
    # Different sequence lengths can share a symbol, e.g. dual_swiglu.
    grid = ", gridX, gridY, gridZ" if by_grid else ""
    for name, calls, ms, registers, shared, threads, *dims in db.execute(f"""
        SELECT value, count(*), sum(end-start)*1e-6, max(registersPerThread),
               max(staticSharedMemory+dynamicSharedMemory), max(blockX*blockY*blockZ){grid}
        FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id
        WHERE start>=? AND start<? GROUP BY value{grid} ORDER BY 3 DESC, value{grid}
    """, bounds):
        row = (version, "gpu", name, calls, round(ms, 5), registers, shared, threads)
        yield (*row, "", *dims) if by_grid else row
    for name, calls, ms in db.execute("""
        SELECT value, count(*), sum(end-start)*1e-6
        FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON nameId=id
        WHERE start>=? AND start<? AND (value LIKE '%Synchronize%' OR value LIKE '%Launch%'
                                         OR value LIKE '%Memcpy%')
        GROUP BY value ORDER BY 3 DESC, value
    """, bounds):
        yield version, "host", name, calls, round(ms, 5), "", "", ""
    for kind, calls, ms, size in db.execute("""
        SELECT copyKind, count(*), sum(end-start)*1e-6, sum(bytes)
        FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND start<?
        GROUP BY copyKind ORDER BY copyKind
    """, bounds):
        yield version, "copy", kind, calls, round(ms, 5), "", "", "", size
    calls, ms, size = db.execute("""
        SELECT count(*), sum(end-start)*1e-6, sum(bytes)
        FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE start>=? AND start<?
    """, bounds).fetchone()
    if calls:
        yield version, "memset", "fill", calls, round(ms, 5), "", "", "", size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--by-grid", action="store_true", help="split kernel totals by CUDA launch grid")
    args = parser.parse_args()
    with args.out.open("x", encoding="utf8", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        header = ("build", "domain", "name_or_copy_kind", "calls", "sum_ms",
                  "max_registers", "max_smem_bytes", "max_threads", "copy_bytes")
        if args.by_grid:
            header += ("grid_x", "grid_y", "grid_z")
        w.writerow(header)
        for label, path in (("a", args.base), ("b", args.candidate)):
            db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                for row in profile(db, label, args.by_grid):
                    w.writerow((*row, *([""] * (len(header) - len(row)))))
            finally:
                db.close()
