"""Reproducible comparative benchmarks for SSMS vs. SSS-Only, AES-Repl, and AONT-RS."""

import csv
import os
from pathlib import Path
import statistics
import time

from src.baselines import (
    aes_repl_recover,
    aes_repl_split,
    aont_rs_recover,
    aont_rs_split,
    sss_only_recover,
    sss_only_split,
)
from src.ssms import ssms_recover, ssms_split

SCHEMES = {
    "SSMS (Proposed)": (ssms_split, ssms_recover),
    "AONT-RS": (aont_rs_split, aont_rs_recover),
    "AES-Repl": (aes_repl_split, aes_repl_recover),
    "SSS-Only": (sss_only_split, sss_only_recover),
}

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _bench_one(split_fn, recover_fn, payload: bytes, k: int, n: int, trials: int) -> dict:
    # Warmup once so lazy allocations/caches stabilize
    shards = split_fn(payload, k, n)
    _ = recover_fn(shards[n - k :])  # Worst-case: drop first (n - k) systematic shards

    split_times: list[float] = []
    rec_times: list[float] = []
    total_bytes = 0
    for _ in range(trials):
        t0 = time.perf_counter()
        shards = split_fn(payload, k, n)
        t1 = time.perf_counter()
        # Worst-case recovery: only parity + remaining data shards (drop first n-k shards)
        recovered = recover_fn(shards[n - k :])
        t2 = time.perf_counter()
        assert len(recovered) == len(payload)
        split_times.append((t1 - t0) * 1000.0)
        rec_times.append((t2 - t1) * 1000.0)
        total_bytes = sum(len(s) for s in shards)

    size_mb = len(payload) / (1024 * 1024)
    split_mean = statistics.mean(split_times)
    rec_mean = statistics.mean(rec_times)
    return {
        "input_bytes": len(payload),
        "total_shard_bytes": total_bytes,
        "amplification": total_bytes / len(payload),
        "split_ms_mean": split_mean,
        "split_ms_std": statistics.stdev(split_times) if trials > 1 else 0.0,
        "rec_ms_mean": rec_mean,
        "rec_ms_std": statistics.stdev(rec_times) if trials > 1 else 0.0,
        "split_mbps": size_mb / (split_mean / 1000.0),
        "rec_mbps": size_mb / (rec_mean / 1000.0),
    }


def run_size_scaling(trials: int = 5) -> None:
    sizes_mb = [1, 5, 10, 25]
    k, n = 3, 5
    rows = []
    for mb in sizes_mb:
        payload = os.urandom(mb * 1024 * 1024)
        for name, (split_fn, rec_fn) in SCHEMES.items():
            metrics = _bench_one(split_fn, rec_fn, payload, k, n, trials)
            rows.append({"scheme": name, "k": k, "n": n, "size_mb": mb, **metrics})
            print(
                f"[size={mb:2d}MB k={k} n={n}] {name:16s} | "
                f"amp={metrics['amplification']:.3f}x | "
                f"split={metrics['split_ms_mean']:.1f}ms ({metrics['split_mbps']:.1f} MB/s) | "
                f"rec={metrics['rec_ms_mean']:.1f}ms ({metrics['rec_mbps']:.1f} MB/s)"
            )

    out_path = RESULTS_DIR / "size_scaling.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_threshold_scaling(trials: int = 5) -> None:
    configs = [(2, 3), (3, 5), (4, 7), (6, 10)]
    mb = 10
    payload = os.urandom(mb * 1024 * 1024)
    rows = []
    for k, n in configs:
        for name, (split_fn, rec_fn) in SCHEMES.items():
            metrics = _bench_one(split_fn, rec_fn, payload, k, n, trials)
            rows.append({"scheme": name, "k": k, "n": n, "size_mb": mb, **metrics})
            print(
                f"[size={mb}MB k={k} n={n}] {name:16s} | "
                f"amp={metrics['amplification']:.3f}x | "
                f"split={metrics['split_ms_mean']:.1f}ms | rec={metrics['rec_ms_mean']:.1f}ms"
            )

    out_path = RESULTS_DIR / "threshold_scaling.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_fault_and_tamper_eval() -> None:
    payload = os.urandom(1024 * 1024)
    k, n = 3, 5
    shards = ssms_split(payload, k, n)
    rows = []

    for dropped in range(n + 1):
        avail = shards[dropped:]
        t0 = time.perf_counter()
        try:
            rec = ssms_recover(avail)
            ok = rec == payload
            err = ""
        except Exception as exc:
            ok = False
            err = type(exc).__name__
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {
                "scenario": f"erasure_drop_{dropped}",
                "available_shards": len(avail),
                "corrupted_shards": 0,
                "recovered": ok,
                "latency_ms": dt_ms,
                "error": err,
            }
        )

    # Corrupt 1 shard (last byte flip) with 4 total shards -> succeeds via SHA-256 rejection + fallback
    bad = bytearray(shards[0])
    bad[-1] ^= 0xFF
    for label, subset in [
        ("tamper_1_of_4_available", [bytes(bad), shards[1], shards[2], shards[3]]),
        ("tamper_1_of_3_available", [bytes(bad), shards[1], shards[2]]),
    ]:
        t0 = time.perf_counter()
        try:
            rec = ssms_recover(subset)
            ok = rec == payload
            err = ""
        except Exception as exc:
            ok = False
            err = type(exc).__name__
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {
                "scenario": label,
                "available_shards": len(subset),
                "corrupted_shards": 1,
                "recovered": ok,
                "latency_ms": dt_ms,
                "error": err,
            }
        )

    out_path = RESULTS_DIR / "fault_tamper.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_size_scaling()
    print("---")
    run_threshold_scaling()
    print("---")
    run_fault_and_tamper_eval()
