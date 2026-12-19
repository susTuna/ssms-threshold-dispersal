"""Unit tests verifying correctness, threshold bounds, erasure tolerance, and active tamper detection."""

import itertools
import os
import pytest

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
    for subset in itertools.combinations(shards, 3):
        assert recover_fn(list(subset)) == payload
    with pytest.raises(ValueError):
        recover_fn(shards[:2])


def test_ssms_empty_payload_and_tamper_detection() -> None:
    assert ssms_recover(ssms_split(b"", 2, 4)[:2]) == b""

    payload = os.urandom(4096)
    shards = ssms_split(payload, 3, 5)

    # 1. Payload bit-flip caught by h_i -> recovers from remaining 3 honest shards
    corrupted = bytearray(shards[0])
    corrupted[-1] ^= 0xFF
    assert ssms_recover([bytes(corrupted), shards[1], shards[2], shards[3]]) == payload
    with pytest.raises(ValueError):
        ssms_recover([bytes(corrupted), shards[1], shards[2]])

    # 2. Header tampering (flipping bit inside hdr_i nonce/orig_len) caught by h_i
    hdr_tampered = bytearray(shards[0])
    hdr_tampered[12] ^= 0x01
    assert ssms_recover([bytes(hdr_tampered), shards[1], shards[2], shards[3]]) == payload
    with pytest.raises(ValueError):
        ssms_recover([bytes(hdr_tampered), shards[1], shards[2]])

    # 3. Partial truncation caught before RS decoding
    truncated = shards[0][:-17]
    assert ssms_recover([truncated, shards[1], shards[2], shards[3]]) == payload
    with pytest.raises(ValueError):
        ssms_recover([truncated, shards[1], shards[2]])

    # 4. Key-share tampering caught by h_i
    ks_tampered = bytearray(shards[0])
    ks_tampered[40] ^= 0x01
    with pytest.raises(ValueError):
        ssms_recover([bytes(ks_tampered), shards[1], shards[2]])


def _forge_consistent_group(
    template_shard: bytes, n: int, count: int, nonce_byte: int
) -> list[bytes]:
    """Craft `count` forged shards sharing identical (hdr_fields, H_{1..n}) and valid local h_i,
    forming a forged majority or tie group that fails only at AES-256-GCM verification."""
    import hashlib
    base_meta = bytearray(template_shard[:36])
    base_meta[24] ^= nonce_byte
    frag_len = len(template_shard) - (36 + 32 + n * 32)
    metas, keys, frags, digests = [], [], [], []
    for idx_1 in range(1, n + 1):
        m = bytearray(base_meta)
        m[3] = idx_1
        ks = os.urandom(32)
        fg = os.urandom(frag_len)
        metas.append(bytes(m))
        keys.append(ks)
        frags.append(fg)
        digests.append(hashlib.sha256(bytes(m) + ks + fg).digest())
    shared_hashes = b"".join(digests)
    return [metas[i] + keys[i] + shared_hashes + frags[i] for i in range(count)]


def test_ssms_forged_majority_and_k2_tie_resilience() -> None:
    # (1, 3): n - k = 2 >= k = 1. Two forged shards share an identical H_{1..n} group and outnumber 1 honest shard.
    payload = os.urandom(2048)
    honest = ssms_split(payload, 1, 3)
    forged = _forge_consistent_group(honest[0], 3, 2, 0x55)
    assert ssms_recover([forged[0], forged[1], honest[2]]) == payload

    # (2, 4): 2 forged shards form a size-2 group tying the 2 honest shards (2 vs 2).
    honest_24 = ssms_split(payload, 2, 4)
    forged_24 = _forge_consistent_group(honest_24[0], 4, 2, 0xAA)
    assert ssms_recover([forged_24[0], forged_24[1], honest_24[2], honest_24[3]]) == payload


def test_ssms_storage_amplification_advantage() -> None:
    payload = os.urandom(100_000)
    k, n = 3, 5
    ssms_total = sum(len(s) for s in ssms_split(payload, k, n))
    sss_total = sum(len(s) for s in sss_only_split(payload, k, n))
    repl_total = sum(len(s) for s in aes_repl_split(payload, k, n))
    assert ssms_total < 1.8 * len(payload)
    assert sss_total >= 5.0 * len(payload)
    assert repl_total >= 5.0 * len(payload)
