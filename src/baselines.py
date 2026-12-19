"""Experimental baselines for comparative evaluation against SSMS:
1. Pure byte-wise Shamir (k, n) Secret Sharing (SSS-Only)
2. AES-256-GCM + Shamir DEK + Full n-times Ciphertext Replication (AES-Repl)
3. Resch & Plank (2011) All-or-Nothing Transform + Reed-Solomon (AONT-RS)
"""

from collections import Counter
import hashlib
import secrets
import struct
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
    parsed = []
    for raw in shards:
        if len(raw) <= _SSS_HDR:
            continue
        magic, k, n, idx_1, orig_len = struct.unpack(_SSS_FMT, raw[:_SSS_HDR])
        if magic == b"SSS1" and 1 <= k <= n <= 255 and 1 <= idx_1 <= n:
            parsed.append(((k, n, orig_len), idx_1, raw[_SSS_HDR:]))
    if not parsed:
        raise ValueError("No valid SSS-only shards found")
    meta, _ = Counter(p[0] for p in parsed).most_common(1)[0]
    k, _, _ = meta
    seen: set[int] = set()
    selected: list[tuple[int, bytes]] = []
    for mk, idx_1, sb in parsed:
        if mk == meta and idx_1 not in seen:
            seen.add(idx_1)
            selected.append((idx_1, sb))
            if len(selected) == k:
                break
    if len(selected) < k:
        raise ValueError(f"Need {k} SSS-only shards, got {len(selected)}")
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
    parsed = []
    for raw in shards:
        if len(raw) <= _REPL_HDR:
            continue
        magic, k, n, idx_1, orig_len, ct_len, nonce, ks, ct_hash = struct.unpack(
            _REPL_FMT, raw[:_REPL_HDR]
        )
        ct = raw[_REPL_HDR:]
        if (
            magic == b"REPL"
            and 1 <= k <= n <= 255
            and 1 <= idx_1 <= n
            and len(ct) == ct_len
            and hashlib.sha256(ct).digest() == ct_hash
        ):
            parsed.append(((k, n, orig_len, ct_len, nonce, ct_hash), idx_1, ks, ct))
    if not parsed:
        raise ValueError("No valid AES-Repl shards found")
    meta, _ = Counter(p[0] for p in parsed).most_common(1)[0]
    k, n, orig_len, _, nonce, _ = meta
    seen: set[int] = set()
    selected: list[tuple[int, bytes, bytes]] = []
    for mk, idx_1, ks, ct in parsed:
        if mk == meta and idx_1 not in seen:
            seen.add(idx_1)
            selected.append((idx_1, ks, ct))
            if len(selected) == k:
                break
    if len(selected) < k:
        raise ValueError(f"Need {k} AES-Repl shards, got {len(selected)}")
    dek = shamir_recover([(idx_1, ks) for idx_1, ks, _ in selected], k)
    aad = struct.pack(">BBBQ", 2, k, n, orig_len)
    return AESGCM(dek).decrypt(nonce, selected[0][2], aad)


# --- Baseline 3: AONT-RS (Resch & Plank, FAST 2011) ---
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
    frag_hashes = b"".join(hashlib.sha256(f).digest() for f in frags)
    return [
        struct.pack(_AONT_FMT, b"AONT", k, n, idx_1, len(data), len(package))
        + frag_hashes
        + frag
        for idx_1, frag in enumerate(frags, start=1)
    ]


def aont_rs_recover(shards: list[bytes]) -> bytes:
    parsed = []
    for raw in shards:
        if len(raw) < _AONT_HDR:
            continue
        magic, k, n, idx_1, orig_len, pkg_len = struct.unpack(
            _AONT_FMT, raw[:_AONT_HDR]
        )
        if magic != b"AONT" or not (1 <= k <= n <= 255) or not (1 <= idx_1 <= n):
            continue
        hashes_end = _AONT_HDR + n * 32
        if len(raw) <= hashes_end:
            continue
        frag_hashes = raw[_AONT_HDR:hashes_end]
        frag = raw[hashes_end:]
        if hashlib.sha256(frag).digest() != frag_hashes[(idx_1 - 1) * 32 : idx_1 * 32]:
            continue
        parsed.append(((k, n, orig_len, pkg_len, frag_hashes), idx_1, frag))
    if not parsed:
        raise ValueError("No valid AONT-RS shards found")
    meta, _ = Counter(p[0] for p in parsed).most_common(1)[0]
    k, n, orig_len, pkg_len, _ = meta
    seen: set[int] = set()
    selected: list[tuple[int, bytes]] = []
    for mk, idx_1, frag in parsed:
        if mk == meta and idx_1 not in seen:
            seen.add(idx_1)
            selected.append((idx_1, frag))
            if len(selected) == k:
                break
    if len(selected) < k:
        raise ValueError(f"Need {k} AONT-RS shards, got {len(selected)}")
    package = rs_decode(
        [f for _, f in selected], [idx - 1 for idx, _ in selected], k, n, pkg_len
    )
    if len(package) <= 32:
        raise ValueError("Corrupted AONT-RS package length")
    ct_with_tag, key_masked = package[:-32], package[-32:]
    key = _xor_bytes(key_masked, hashlib.sha256(ct_with_tag).digest())
    aad = struct.pack(">BBBQ", 3, k, n, orig_len)
    return AESGCM(key).decrypt(_AONT_NONCE, ct_with_tag, aad)
