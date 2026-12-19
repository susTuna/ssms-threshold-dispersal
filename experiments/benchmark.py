"""Reproducible 30-trial benchmarks: size/threshold scaling, stage profiling, primitive ceilings, and tamper tests."""

import csv
import hashlib
import os
from pathlib import Path
import secrets
import statistics
import time
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from src.baselines import (
    aes_repl_recover,
    aes_repl_split,
    aont_rs_recover,
    aont_rs_split,
    sss_only_recover,
    sss_only_split,
)
from src.gf256 import rs_decode, rs_encode, shamir_recover, shamir_split
from src.ssms import ssms_recover, ssms_split

SCHEMES = {
    "SSMS (This work)": (ssms_split, ssms_recover),
    "AONT-RS": (aont_rs_split, aont_rs_recover),
    "AES-Repl": (aes_repl_split, aes_repl_recover),
    "SSS-Only": (sss_only_split, sss_only_recover),
}

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TRIALS = 30
WARMUPS = 3


def _stats(times_ms: list[float], size_mib: float) -> tuple[float, float, float]:
    mean_ms = statistics.mean(times_ms)
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    mbps = size_mib / (mean_ms / 1000.0)
    return mean_ms, std_ms, mbps


def _bench_one(split_fn, recover_fn, payload: bytes, k: int, n: int) -> dict:
    for _ in range(WARMUPS):
        shards = split_fn(payload, k, n)
        _ = recover_fn(shards[n - k :])

    split_times: list[float] = []
    rec_times: list[float] = []
    total_bytes = 0
    for _ in range(TRIALS):
        t0 = time.perf_counter()
        shards = split_fn(payload, k, n)
        t1 = time.perf_counter()
        recovered = recover_fn(shards[n - k :])
        t2 = time.perf_counter()
        assert len(recovered) == len(payload)
        split_times.append((t1 - t0) * 1000.0)
        rec_times.append((t2 - t1) * 1000.0)
        total_bytes = sum(len(s) for s in shards)

    size_mib = len(payload) / (1024 * 1024)
    sp_mean, sp_std, sp_mbps = _stats(split_times, size_mib)
    rc_mean, rc_std, rc_mbps = _stats(rec_times, size_mib)
    return {
        "input_bytes": len(payload),
        "total_shard_bytes": total_bytes,
        "amplification": total_bytes / len(payload),
        "split_ms_mean": sp_mean,
        "split_ms_std": sp_std,
        "rec_ms_mean": rc_mean,
        "rec_ms_std": rc_std,
        "split_mbps": sp_mbps,
        "rec_mbps": rc_mbps,
    }


def run_scaling_benchmarks() -> None:
    """Run unified size-scaling and threshold-scaling sweeps (reusing (3,5) 10 MiB across both tables)."""
    k_fixed, n_fixed = 3, 5
    payloads = {mb: os.urandom(mb * 1024 * 1024) for mb in [1, 5, 10, 25]}
    size_rows = []
    shared_10mib_3_5: dict[str, dict] = {}

    for mb, payload in payloads.items():
        for name, (split_fn, rec_fn) in SCHEMES.items():
            metrics = _bench_one(split_fn, rec_fn, payload, k_fixed, n_fixed)
            row = {"scheme": name, "k": k_fixed, "n": n_fixed, "size_mib": mb, **metrics}
            size_rows.append(row)
            if mb == 10:
                shared_10mib_3_5[name] = row
            print(
                f"[size={mb:2d}MiB k=3 n=5] {name:16s} | amp={metrics['amplification']:.3f}x | "
                f"split={metrics['split_ms_mean']:.2f}+-{metrics['split_ms_std']:.2f}ms | "
                f"rec={metrics['rec_ms_mean']:.2f}+-{metrics['rec_ms_std']:.2f}ms"
            )

    with (RESULTS_DIR / "size_scaling.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(size_rows[0].keys()))
        writer.writeheader()
        writer.writerows(size_rows)

    thresh_rows = []
    payload_10 = payloads[10]
    for k, n in [(2, 3), (3, 5), (4, 7), (6, 10)]:
        for name, (split_fn, rec_fn) in SCHEMES.items():
            if (k, n) == (3, 5):
                row = shared_10mib_3_5[name]
            else:
                metrics = _bench_one(split_fn, rec_fn, payload_10, k, n)
                row = {"scheme": name, "k": k, "n": n, "size_mib": 10, **metrics}
            thresh_rows.append(row)
            print(
                f"[size=10MiB k={k} n={n}] {name:16s} | amp={row['amplification']:.3f}x | "
                f"split={row['split_ms_mean']:.2f}+-{row['split_ms_std']:.2f}ms | "
                f"rec={row['rec_ms_mean']:.2f}+-{row['rec_ms_std']:.2f}ms"
            )

    with (RESULTS_DIR / "threshold_scaling.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(thresh_rows[0].keys()))
        writer.writeheader()
        writer.writerows(thresh_rows)


def run_small_file_and_zero_erasure() -> None:
    """Measure 512 B config-file amplification and 0-erasure systematic SSMS recovery."""
    small_payload = os.urandom(512)
    small_rows = []
    for k, n in [(2, 3), (3, 5), (6, 10)]:
        for name, (split_fn, _) in SCHEMES.items():
            total_b = sum(len(s) for s in split_fn(small_payload, k, n))
            small_rows.append(
                {
                    "scheme": name,
                    "k": k,
                    "n": n,
                    "input_bytes": 512,
                    "total_shard_bytes": total_b,
                    "amplification": total_b / 512.0,
                }
            )
    with (RESULTS_DIR / "small_file.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(small_rows[0].keys()))
        writer.writeheader()
        writer.writerows(small_rows)

    # 0-erasure vs worst-case parity recovery for SSMS at 10 MiB, (3, 5)
    payload_10 = os.urandom(10 * 1024 * 1024)
    for _ in range(WARMUPS):
        shards = ssms_split(payload_10, 3, 5)
        _ = ssms_recover(shards[:3])
        _ = ssms_recover(shards[2:])
    zero_times, worst_times = [], []
    shards = ssms_split(payload_10, 3, 5)
    for _ in range(TRIALS):
        t0 = time.perf_counter()
        _ = ssms_recover(shards[:3])
        t1 = time.perf_counter()
        _ = ssms_recover(shards[2:])
        t2 = time.perf_counter()
        zero_times.append((t1 - t0) * 1000.0)
        worst_times.append((t2 - t1) * 1000.0)
    print(
        f"[SSMS 10MiB (3,5)] 0-erasure rec={statistics.mean(zero_times):.2f}+-{statistics.stdev(zero_times):.2f}ms | "
        f"worst-case rec={statistics.mean(worst_times):.2f}+-{statistics.stdev(worst_times):.2f}ms"
    )
    with (RESULTS_DIR / "zero_vs_worst_erasure.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "rec_ms_mean", "rec_ms_std", "rec_mbps"])
        writer.writeheader()
        for label, ts in [("systematic_0_erasure", zero_times), ("parity_worst_case", worst_times)]:
            m, sd, mbps = _stats(ts, 10.0)
            writer.writerow({"mode": label, "rec_ms_mean": m, "rec_ms_std": sd, "rec_mbps": mbps})


def run_stage_profiling_and_ceilings() -> None:
    """Measure standalone primitive ceilings and SSMS stage-by-stage timing on 10 MiB, (3, 5)."""
    payload = os.urandom(10 * 1024 * 1024)
    dek = secrets.token_bytes(32)
    nonce = secrets.token_bytes(12)
    aad = b"\x01\x03\x05" + (10 * 1024 * 1024).to_bytes(8, "big")
    aead = AESGCM(dek)

    for _ in range(WARMUPS):
        ct = aead.encrypt(nonce, payload, aad)
        _ = aead.decrypt(nonce, ct, aad)
        _ = hashlib.sha256(payload).digest()
        _ = bytes(payload)
        frags = rs_encode(ct, 3, 5)
        _ = rs_decode(frags[2:], [2, 3, 4], 3, 5, len(ct))
        ks = shamir_split(dek, 3, 5)
        _ = shamir_recover(ks[:3], 3)

    t_enc, t_dec, t_sha_full, t_copy = [], [], [], []
    t_rs_enc, t_rs_dec, t_sha_frags, t_sss_sp, t_sss_rc = [], [], [], [], []

    for _ in range(TRIALS):
        t0 = time.perf_counter()
        ct = aead.encrypt(nonce, payload, aad)
        t1 = time.perf_counter()
        _ = aead.decrypt(nonce, ct, aad)
        t2 = time.perf_counter()
        _ = hashlib.sha256(ct).digest()
        t3 = time.perf_counter()
        _ = bytes(bytearray(ct))
        t4 = time.perf_counter()
        frags = rs_encode(ct, 3, 5)
        t5 = time.perf_counter()
        _ = rs_decode(frags[2:], [2, 3, 4], 3, 5, len(ct))
        t6 = time.perf_counter()
        _ = [hashlib.sha256(f).digest() for f in frags]
        t7 = time.perf_counter()
        ks = shamir_split(dek, 3, 5)
        t8 = time.perf_counter()
        _ = shamir_recover(ks[:3], 3)
        t9 = time.perf_counter()

        t_enc.append((t1 - t0) * 1000.0)
        t_dec.append((t2 - t1) * 1000.0)
        t_sha_full.append((t3 - t2) * 1000.0)
        t_copy.append((t4 - t3) * 1000.0)
        t_rs_enc.append((t5 - t4) * 1000.0)
        t_rs_dec.append((t6 - t5) * 1000.0)
        t_sha_frags.append((t7 - t6) * 1000.0)
        t_sss_sp.append((t8 - t7) * 1000.0)
        t_sss_rc.append((t9 - t8) * 1000.0)

    items = [
        ("AES-256-GCM Encrypt (10 MiB)", t_enc),
        ("AES-256-GCM Decrypt (10 MiB)", t_dec),
        ("SHA-256 Full Buffer (10 MiB)", t_sha_full),
        ("Bytearray Copy (10 MiB)", t_copy),
        ("Cauchy RS(5,3) Encode (10 MiB)", t_rs_enc),
        ("Cauchy RS(5,3) Worst Decode (10 MiB)", t_rs_dec),
        ("SHA-256 5 Fragments (16.7 MiB total)", t_sha_frags),
        ("Shamir(3,5) Split (32 B DEK)", t_sss_sp),
        ("Shamir(3,5) Recover (32 B DEK)", t_sss_rc),
    ]
    rows = []
    for label, ts in items:
        m, sd, mbps = _stats(ts, 10.0)
        rows.append({"component": label, "ms_mean": m, "ms_std": sd, "equiv_mbps": mbps})
        print(f"[stage] {label:36s}: {m:6.3f} +- {sd:5.3f} ms ({mbps:7.1f} MiB/s)")

    with (RESULTS_DIR / "stage_profile.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_fault_and_tamper_eval() -> None:
    payload = os.urandom(1024 * 1024)
    shards_35 = ssms_split(payload, 3, 5)
    shards_13 = ssms_split(payload, 1, 3)
    shards_24 = ssms_split(payload, 2, 4)

    def _corrupt_byte(s: bytes, idx: int) -> bytes:
        b = bytearray(s)
        b[idx] ^= 0xFF
        return bytes(b)

    def _forge_group(template: bytes, n: int, count: int, nb: int) -> list[bytes]:
        base = bytearray(template[:36])
        base[24] ^= nb
        flen = len(template) - (36 + 32 + n * 32)
        ms, ks, fgs, hs = [], [], [], []
        for idx_1 in range(1, n + 1):
            m = bytearray(base)
            m[3] = idx_1
            k_s = os.urandom(32)
            fg = os.urandom(flen)
            ms.append(bytes(m))
            ks.append(k_s)
            fgs.append(fg)
            hs.append(hashlib.sha256(bytes(m) + k_s + fg).digest())
        hh = b"".join(hs)
        return [ms[i] + ks[i] + hh + fgs[i] for i in range(count)]

    forged_13 = _forge_group(shards_13[0], 3, 2, 0x55)
    forged_24 = _forge_group(shards_24[0], 4, 2, 0xAA)

    scenarios = [
        ("erasure_drop_0", shards_35, 0),
        ("erasure_drop_1", shards_35[1:], 0),
        ("erasure_drop_2", shards_35[2:], 0),
        ("erasure_drop_3", shards_35[3:], 0),
        ("payload_flip_1_of_4", [_corrupt_byte(shards_35[0], -1), shards_35[1], shards_35[2], shards_35[3]], 1),
        ("payload_flip_1_of_3", [_corrupt_byte(shards_35[0], -1), shards_35[1], shards_35[2]], 1),
        ("header_flip_1_of_4", [_corrupt_byte(shards_35[0], 12), shards_35[1], shards_35[2], shards_35[3]], 1),
        ("header_flip_1_of_3", [_corrupt_byte(shards_35[0], 12), shards_35[1], shards_35[2]], 1),
        ("truncate_1_of_4", [shards_35[0][:-17], shards_35[1], shards_35[2], shards_35[3]], 1),
        ("truncate_1_of_3", [shards_35[0][:-17], shards_35[1], shards_35[2]], 1),
        ("forged_majority_1_of_3", [forged_13[0], forged_13[1], shards_13[2]], 2),
        ("forged_tie_2_of_4", [forged_24[0], forged_24[1], shards_24[2], shards_24[3]], 2),
    ]

    rows = []
    for name, subset, corrupt_cnt in scenarios:
        times = []
        ok = False
        err = ""
        for _ in range(TRIALS):
            t0 = time.perf_counter()
            try:
                rec = ssms_recover(subset)
                ok = rec == payload
                err = ""
            except Exception as exc:
                ok = False
                err = type(exc).__name__
            times.append((time.perf_counter() - t0) * 1000.0)
        rows.append(
            {
                "scenario": name,
                "available_shards": len(subset),
                "corrupted_shards": corrupt_cnt,
                "recovered": ok,
                "latency_ms_mean": statistics.mean(times),
                "latency_ms_std": statistics.stdev(times),
                "error": err,
            }
        )
        print(
            f"[fault] {name:24s} | ok={str(ok):5s} | "
            f"{statistics.mean(times):.2f}+-{statistics.stdev(times):.2f}ms | {err}"
        )

    with (RESULTS_DIR / "fault_tamper.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_scaling_benchmarks()
    print("---")
    run_small_file_and_zero_erasure()
    print("---")
    run_stage_profiling_and_ceilings()
    print("---")
    run_fault_and_tamper_eval()
