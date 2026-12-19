"""Unit tests verifying correctness, threshold bounds, erasure tolerance, and tamper detection."""

import itertools
import os
import pytest
from cryptography.exceptions import InvalidTag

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


@pytest.mark.parametrize("k,n", [(1, 3), (2, 3), (3, 5), (4, 7)])
def test_gf256_rs_all_k_subsets(k: int, n: int) -> None:
    data = os.urandom(4099)
    frags = rs_encode(data, k, n)
    assert len(frags) == n
    assert len({len(f) for f in frags}) == 1
    for subset in itertools.combinations(range(n), k):
        recovered = rs_decode([frags[i] for i in subset], list(subset), k, n, len(data))
        assert recovered == data


def test_shamir_threshold_and_insufficient_shares() -> None:
    secret = os.urandom(32)
    shares = shamir_split(secret, 3, 5)
    for subset in itertools.combinations(shares, 3):
        assert shamir_recover(list(subset), 3) == secret
    with pytest.raises(ValueError):
        shamir_recover(shares[:2], 3)


@pytest.mark.parametrize(
    "split_fn,recover_fn",
    [
        (ssms_split, ssms_recover),
        (sss_only_split, sss_only_recover),
        (aes_repl_split, aes_repl_recover),
        (aont_rs_split, aont_rs_recover),
    ],
)
def test_all_schemes_roundtrip_and_erasure_subsets(split_fn, recover_fn) -> None:
    payload = os.urandom(8193)
    shards = split_fn(payload, 3, 5)
    assert len(shards) == 5
    # Any 3 of 5 shards (tolerating 2 erasures) must recover exact payload
    for subset in itertools.combinations(shards, 3):
        assert recover_fn(list(subset)) == payload
    # Fewer than k=3 shards must fail
    with pytest.raises(ValueError):
        recover_fn(shards[:2])


def test_ssms_empty_payload_and_tamper_detection() -> None:
    assert ssms_recover(ssms_split(b"", 2, 4)[:2]) == b""

    payload = os.urandom(4096)
    shards = ssms_split(payload, 3, 5)

    # 1. Corrupt last byte of shard 0 (fragment tampering) -> caught by SHA-256, falls back to shards 1,2,3
    corrupted = bytearray(shards[0])
    corrupted[-1] ^= 0xFF
    assert ssms_recover([bytes(corrupted), shards[1], shards[2], shards[3]]) == payload

    # 2. With only 3 shards where one is corrupted -> rejected cleanly
    with pytest.raises(ValueError):
        ssms_recover([bytes(corrupted), shards[1], shards[2]])

    # 3. Bypass hash check by replacing a shard's key_share and recomputing? Wait:
    # Even if an attacker crafts matching hash on one shard with wrong key_share (only 3 shards),
    # AES-GCM catches the invalid key at decryption time.
    bad_shard = bytearray(shards[0])
    bad_shard[25] ^= 0x01  # flips bit inside key_share
    with pytest.raises((ValueError, InvalidTag)):
        ssms_recover([bytes(bad_shard), shards[1], shards[2]])


def test_ssms_storage_amplification_advantage() -> None:
    payload = os.urandom(100_000)
    k, n = 3, 5
    ssms_total = sum(len(s) for s in ssms_split(payload, k, n))
    sss_total = sum(len(s) for s in sss_only_split(payload, k, n))
    repl_total = sum(len(s) for s in aes_repl_split(payload, k, n))
    # SSMS should be ~ (n/k) = 1.67x, whereas SSS-only and AES-Repl are ~ n = 5.0x
    assert ssms_total < 1.8 * len(payload)
    assert sss_total >= 5.0 * len(payload)
    assert repl_total >= 5.0 * len(payload)
