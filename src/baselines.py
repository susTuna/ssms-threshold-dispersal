"""Experimental baselines for comparative evaluation against SSMS:
1. Pure byte-wise Shamir (k, n) Secret Sharing (SSS-Only)
2. AES-256-GCM + Shamir DEK + Full n-times Ciphertext Replication (AES-Repl)
3. Resch & Plank (2011) All-or-Nothing Transform + Reed-Solomon (AONT-RS, single-pass AONT hash)
"""

from collections import defaultdict
import hashlib
import itertools
import secrets
import struct
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .gf256 import rs_decode, rs_encode, shamir_recover, shamir_split

# --- Baseline 1: Pure byte-wise Shamir SSS ---
_SSS_FMT = ">4sBBBQ"
_SSS_HDR = struct.calcsize(_SSS_FMT)


def sss_only_split(data: bytes, k: int, n: int) -> list[bytes]:
    if not data:
        raise ValueError("SSS-only baseline requires non-empty input")
    shares = shamir_split(data, k, n)
    return [
        struct.pack(_SSS_FMT, b"SSS1", k, n, idx_1, len(data)) + share_bytes
        for idx_1, share_bytes in shares
    ]


def sss_only_recover(shards: list[bytes]) -> bytes:
    groups: dict[tuple[int, int, int], dict[int, bytes]] = defaultdict(dict)
    for raw in shards:
        if len(raw) <= _SSS_HDR:
            continue
        magic, k, n, idx_1, orig_len = struct.unpack(_SSS_FMT, raw[:_SSS_HDR])
        share = raw[_SSS_HDR:]
        if magic == b"SSS1" and 1 <= k <= n <= 255 and 1 <= idx_1 <= n and len(share) == orig_len:
            groups[(k, n, orig_len)].setdefault(idx_1, share)
    if not groups:
        raise ValueError("No valid SSS-only shards found")
    (k, _, _), idx_map = max(groups.items(), key=lambda kv: len(kv[1]))
    if len(idx_map) < k:
        raise ValueError(f"Need {k} SSS-only shards, got {len(idx_map)}")
    selected = sorted(idx_map.items())[:k]
    return shamir_recover(selected, k)


# --- Baseline 2: AES-256-GCM + Shamir DEK + Full n-times Replication ---
_REPL_FMT = ">4sBBBQQ12s32s32s"
_REPL_HDR = struct.calcsize(_REPL_FMT)


def aes_repl_split(data: bytes, k: int, n: int) -> list[bytes]:
    dek = secrets.token_bytes(32)
    nonce = secrets.token_bytes(12)
    aad = struct.pack(">BBBQ", 2, k, n, len(data))
    ct_with_tag = AESGCM(dek).encrypt(nonce, data, aad)
    ct_hash = hashlib.sha256(ct_with_tag).digest()
    key_shares = shamir_split(dek, k, n)
    return [
        struct.pack(
            _REPL_FMT,
            b"REPL",
            k,
            n,
            idx_1,
            len(data),
            len(ct_with_tag),
            nonce,
            ks,
            ct_hash,
        )
        + ct_with_tag
        for idx_1, ks in key_shares
    ]


def aes_repl_recover(shards: list[bytes]) -> bytes:
    """Recover using one integrity-verified ciphertext replica plus k distinct key shares."""
    groups: dict[tuple, dict[int, tuple[bytes, bytes]]] = defaultdict(dict)
    for raw in shards:
        if len(raw) <= _REPL_HDR:
            continue
        magic, k, n, idx_1, orig_len, ct_len, nonce, ks, ct_hash = struct.unpack(
            _REPL_FMT, raw[:_REPL_HDR]
        )
        ct = raw[_REPL_HDR:]
        if magic == b"REPL" and 1 <= k <= n <= 255 and 1 <= idx_1 <= n and len(ct) == ct_len:
            groups[(k, n, orig_len, ct_len, nonce, ct_hash)].setdefault(idx_1, (ks, ct))
    if not groups:
        raise ValueError("No valid AES-Repl shards found")

    for (k, n, orig_len, _, nonce, ct_hash), idx_map in sorted(
        groups.items(), key=lambda kv: len(kv[1]), reverse=True
    ):
        if len(idx_map) < k:
            continue
        # Verify ciphertext hash only once on an intact replica (not k redundant times)
        intact_ct = next(
            (ct for _, ct in idx_map.values() if hashlib.sha256(ct).digest() == ct_hash),
            None,
        )
        if intact_ct is None:
            continue
        aad = struct.pack(">BBBQ", 2, k, n, orig_len)
        items = sorted(idx_map.items())
        for subset in itertools.islice(itertools.combinations(items, k), 64):
            try:
                dek = shamir_recover([(idx_1, ks) for idx_1, (ks, _) in subset], k)
                return AESGCM(dek).decrypt(nonce, intact_ct, aad)
            except InvalidTag:
                continue

    raise ValueError("No valid AES-Repl recovery set found")


# --- Baseline 3: AONT-RS (Resch & Plank, FAST 2011; single-pass AONT hash) ---
_AONT_FMT = ">4sBBBQQ"
_AONT_HDR = struct.calcsize(_AONT_FMT)
_AONT_NONCE = b"\x00" * 12  # Safe: fresh random 256-bit key per package


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def aont_rs_split(data: bytes, k: int, n: int) -> list[bytes]:
    key = secrets.token_bytes(32)
    aad = struct.pack(">BBBQ", 3, k, n, len(data))
    ct_with_tag = AESGCM(key).encrypt(_AONT_NONCE, data, aad)
    key_masked = _xor_bytes(key, hashlib.sha256(ct_with_tag).digest())
    package = ct_with_tag + key_masked

    frags = rs_encode(package, k, n)
    return [
        struct.pack(_AONT_FMT, b"AONT", k, n, idx_1, len(data), len(package)) + frag
        for idx_1, frag in enumerate(frags, start=1)
    ]


def aont_rs_recover(shards: list[bytes]) -> bytes:
    groups: dict[tuple[int, int, int, int], dict[int, bytes]] = defaultdict(dict)
    for raw in shards:
        if len(raw) <= _AONT_HDR:
            continue
        magic, k, n, idx_1, orig_len, pkg_len = struct.unpack(
            _AONT_FMT, raw[:_AONT_HDR]
        )
        if not (magic == b"AONT" and 1 <= k <= n <= 255 and 1 <= idx_1 <= n):
            continue
        frag = raw[_AONT_HDR:]
        expected_frag_len = ((pkg_len + k - 1) // k) if pkg_len > 0 else 1
        if len(frag) == expected_frag_len:
            groups[(k, n, orig_len, pkg_len)].setdefault(idx_1, frag)
    if not groups:
        raise ValueError("No valid AONT-RS shards found")

    for (k, n, orig_len, pkg_len), idx_map in sorted(
        groups.items(), key=lambda kv: len(kv[1]), reverse=True
    ):
        if len(idx_map) < k:
            continue
        aad = struct.pack(">BBBQ", 3, k, n, orig_len)
        items = sorted(idx_map.items())
        for subset in itertools.islice(itertools.combinations(items, k), 64):
            try:
                package = rs_decode(
                    [frag for _, frag in subset], [idx - 1 for idx, _ in subset], k, n, pkg_len
                )
                if len(package) <= 32:
                    continue
                ct_with_tag, key_masked = package[:-32], package[-32:]
                key = _xor_bytes(key_masked, hashlib.sha256(ct_with_tag).digest())
                return AESGCM(key).decrypt(_AONT_NONCE, ct_with_tag, aad)
            except InvalidTag:
                continue

    raise ValueError("No valid AONT-RS recovery set found")
