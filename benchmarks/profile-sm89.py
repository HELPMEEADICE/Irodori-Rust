"""Summarize one post-warmup request in each Nsight Systems SQLite export."""
import argparse
import csv
from pathlib import Path
import sqlite3


def profile(db, version):
    # Each 60 s request returns exactly 48,000 * 60 FP32 samples.
    transfers = db.execute("""
        SELECT end FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE copyKind=2 AND bytes=11520000 ORDER BY start
    """).fetchall()
    if len(transfers) != 2:
        raise ValueError("expected --warmup 1 --runs 1 with --seconds 60")
    bounds = (transfers[0][0], transfers[1][0])
    for name, calls, ms, registers, shared, threads in db.execute("""
        SELECT value, count(*), sum(end-start)*1e-6, max(registersPerThread),
               max(staticSharedMemory+dynamicSharedMemory), max(blockX*blockY*blockZ)
        FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id
        WHERE start>=? AND start<? GROUP BY value ORDER BY 3 DESC, value
    """, bounds):
        yield version, "gpu", name, calls, round(ms, 5), registers, shared, threads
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
    args = parser.parse_args()
    with args.out.open("x", encoding="utf8", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(("build", "domain", "name_or_copy_kind", "calls", "sum_ms",
                    "max_registers", "max_smem_bytes", "max_threads", "copy_bytes"))
        for label, path in (("a", args.base), ("b", args.candidate)):
            db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                for row in profile(db, label):
                    w.writerow((*row, *([""] * (9 - len(row)))))
            finally:
                db.close()
