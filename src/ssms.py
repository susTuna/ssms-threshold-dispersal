"""Storage-efficient fault-tolerant backup using Secret Sharing Made Short (SSMS):
AES-256-GCM (NIST SP 800-38D) + Systematic Cauchy RS(n, k) + Shamir(k, n) + authenticated shard headers.
"""

from collections import defaultdict
import hashlib
import itertools
import secrets
import struct
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .gf256 import rs_decode, rs_encode, shamir_recover, shamir_split

_MAGIC = b"SSMS1"
# Fixed prefix: magic(5) + k(1) + n(1) + idx(1) + orig_len(8) + ct_len(8) + nonce(12) = 36 bytes
_META_FMT = ">5sBBBQQ12s"
_META_SIZE = struct.calcsize(_META_FMT)
_KEY_SHARE_SIZE = 32
_MAX_FALLBACK_SUBSETS = 256


def _build_aad(k: int, n: int, orig_len: int) -> bytes:
    return struct.pack(">BBBQ", 1, k, n, orig_len)


def ssms_split(data: bytes, k: int, n: int) -> list[bytes]:
    """Encrypt data with AES-256-GCM, RS-disperse ciphertext, Shamir-split DEK, and bind per-shard digests."""
    if not (1 <= k <= n <= 255):
        raise ValueError(f"Invalid threshold parameters: k={k}, n={n}")

    dek = secrets.token_bytes(32)
    nonce = secrets.token_bytes(12)
    aad = _build_aad(k, n, len(data))
    ct_with_tag = AESGCM(dek).encrypt(nonce, data, aad)

    frags = rs_encode(ct_with_tag, k, n)
    key_shares = shamir_split(dek, k, n)

    metas = [
        struct.pack(_META_FMT, _MAGIC, k, n, idx_1, len(data), len(ct_with_tag), nonce)
        for idx_1, _ in key_shares
    ]
    # Bind each shard's header metadata, key share, and fragment into h_i
    shard_hashes = b"".join(
        hashlib.sha256(meta + ks + frags[idx_1 - 1]).digest()
        for meta, (idx_1, ks) in zip(metas, key_shares)
    )

    return [
        meta + ks + shard_hashes + frags[idx_1 - 1]
        for meta, (idx_1, ks) in zip(metas, key_shares)
    ]


def _parse_shard(raw: bytes) -> tuple[tuple[int, int, int, int, bytes, bytes], int, bytes, bytes] | None:
    if len(raw) < _META_SIZE + _KEY_SHARE_SIZE:
        return None
    meta_bytes = raw[:_META_SIZE]
    magic, k, n, idx_1, orig_len, ct_len, nonce = struct.unpack(_META_FMT, meta_bytes)
    if magic != _MAGIC or not (1 <= k <= n <= 255) or not (1 <= idx_1 <= n):
        return None

    ks_end = _META_SIZE + _KEY_SHARE_SIZE
    hashes_end = ks_end + n * 32
    if len(raw) <= hashes_end:
        return None

    key_share = raw[_META_SIZE:ks_end]
    shard_hashes = raw[ks_end:hashes_end]
    frag = raw[hashes_end:]

    expected_frag_len = ((ct_len + k - 1) // k) if ct_len > 0 else 1
    if len(frag) != expected_frag_len:
        return None

    expected_hash = shard_hashes[(idx_1 - 1) * 32 : idx_1 * 32]
    if hashlib.sha256(meta_bytes + key_share + frag).digest() != expected_hash:
        return None

    group_key = (k, n, orig_len, ct_len, nonce, shard_hashes)
    return group_key, idx_1, key_share, frag


def ssms_recover(shards: list[bytes]) -> bytes:
    """Verify per-shard SHA-256 commitments (including headers) and recover via AEAD-authenticated k-subsets."""
    groups: dict[tuple, dict[int, tuple[bytes, bytes]]] = defaultdict(dict)
    for raw in shards:
        parsed = _parse_shard(raw)
        if parsed is None:
            continue
        group_key, idx_1, key_share, frag = parsed
        groups[group_key].setdefault(idx_1, (key_share, frag))

    if not groups:
        raise ValueError("No shards passed per-shard SHA-256 integrity verification")

    # Try consistent header/hash-table groups largest-first; AES-GCM authenticates the true group
    # even when n - k >= k malicious shards forge an alternative majority group.
    sorted_groups = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)
    for (k, n, orig_len, ct_len, nonce, _), idx_map in sorted_groups:
        if len(idx_map) < k:
            continue
        items = sorted(idx_map.items())
        aad = _build_aad(k, n, orig_len)
        for subset in itertools.islice(itertools.combinations(items, k), _MAX_FALLBACK_SUBSETS):
            key_shares = [(idx_1, ks) for idx_1, (ks, _) in subset]
            frags = [frag for _, (_, frag) in subset]
            frag_indices = [idx_1 - 1 for idx_1, _ in subset]
            try:
                dek = shamir_recover(key_shares, k)
                ct_with_tag = rs_decode(frags, frag_indices, k, n, ct_len)
                return AESGCM(dek).decrypt(nonce, ct_with_tag, aad)
            except InvalidTag:
                continue

    raise ValueError("No valid k-subset passed SHA-256 and AES-256-GCM verification")
