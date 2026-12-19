"""Storage-efficient fault-tolerant backup using Secret Sharing Made Short (SSMS):
AES-256-GCM (NIST SP 800-38D) + Systematic Cauchy RS(n, k) + Shamir(k, n) + SHA-256 digests.
"""

from collections import Counter
import hashlib
import secrets
import struct
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .gf256 import rs_decode, rs_encode, shamir_recover, shamir_split

_MAGIC = b"SSMS1"
_HEADER_FMT = ">5sBBBQQ12s32s"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)


def _build_aad(k: int, n: int, orig_len: int) -> bytes:
    return struct.pack(">BBBQ", 1, k, n, orig_len)


def ssms_split(data: bytes, k: int, n: int) -> list[bytes]:
    """Encrypt data with AES-256-GCM, RS-disperse ciphertext, Shamir-split DEK, and bind SHA-256 digests."""
    if not (1 <= k <= n <= 255):
        raise ValueError(f"Invalid threshold parameters: k={k}, n={n}")

    dek = secrets.token_bytes(32)
    nonce = secrets.token_bytes(12)
    aad = _build_aad(k, n, len(data))
    ct_with_tag = AESGCM(dek).encrypt(nonce, data, aad)

    frags = rs_encode(ct_with_tag, k, n)
    key_shares = shamir_split(dek, k, n)
    shard_hashes = b"".join(
        hashlib.sha256(ks + frags[idx_1 - 1]).digest() for idx_1, ks in key_shares
    )

    shards: list[bytes] = []
    for idx_1, key_share in key_shares:
        frag = frags[idx_1 - 1]
        header = struct.pack(
            _HEADER_FMT,
            _MAGIC,
            k,
            n,
            idx_1,
            len(data),
            len(ct_with_tag),
            nonce,
            key_share,
        )
        shards.append(header + shard_hashes + frag)
    return shards


def _parse_shard(raw: bytes) -> tuple[tuple[int, int, int, int, bytes, bytes], int, bytes, bytes] | None:
    if len(raw) < _HEADER_SIZE:
        return None
    magic, k, n, idx_1, orig_len, ct_len, nonce, key_share = struct.unpack(
        _HEADER_FMT, raw[:_HEADER_SIZE]
    )
    if magic != _MAGIC or not (1 <= k <= n <= 255) or not (1 <= idx_1 <= n):
        return None
    hashes_end = _HEADER_SIZE + n * 32
    if len(raw) <= hashes_end:
        return None
    frag_hashes = raw[_HEADER_SIZE:hashes_end]
    frag = raw[hashes_end:]
    expected_hash = frag_hashes[(idx_1 - 1) * 32 : idx_1 * 32]
    if hashlib.sha256(key_share + frag).digest() != expected_hash:
        return None
    meta_key = (k, n, orig_len, ct_len, nonce, frag_hashes)
    return meta_key, idx_1, key_share, frag


def ssms_recover(shards: list[bytes]) -> bytes:
    """Verify per-shard SHA-256 digests, reconstruct DEK and ciphertext from k shards, and AES-GCM decrypt."""
    parsed = [p for s in shards if (p := _parse_shard(s)) is not None]
    if not parsed:
        raise ValueError("No shards passed per-shard SHA-256 integrity verification")

    # Select the majority consistent metadata group (resists single-shard header tampering).
    meta_key, _ = Counter(p[0] for p in parsed).most_common(1)[0]
    k, n, orig_len, ct_len, nonce, _ = meta_key

    seen_idx: set[int] = set()
    selected: list[tuple[int, bytes, bytes]] = []
    for mk, idx_1, key_share, frag in parsed:
        if mk == meta_key and idx_1 not in seen_idx:
            seen_idx.add(idx_1)
            selected.append((idx_1, key_share, frag))
            if len(selected) == k:
                break

    if len(selected) < k:
        raise ValueError(f"Need {k} valid consistent shards, found {len(selected)}")

    key_shares = [(idx_1, ks) for idx_1, ks, _ in selected]
    frags = [f for _, _, f in selected]
    frag_indices = [idx_1 - 1 for idx_1, _, _ in selected]

    dek = shamir_recover(key_shares, k)
    ct_with_tag = rs_decode(frags, frag_indices, k, n, ct_len)
    return AESGCM(dek).decrypt(nonce, ct_with_tag, _build_aad(k, n, orig_len))
