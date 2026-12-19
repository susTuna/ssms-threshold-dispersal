"""GF(2^8) arithmetic, Cauchy Reed-Solomon erasure coding, and Shamir secret sharing."""

import secrets
import numpy as np

# Primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D)
_PRIM_POLY = 0x11D


def _build_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    exp = np.zeros(512, dtype=np.uint8)
    log = np.zeros(256, dtype=np.uint8)
    x = 1
    for i in range(255):
        exp[i] = x
        exp[i + 255] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _PRIM_POLY

    mul = np.zeros((256, 256), dtype=np.uint8)
    for a in range(1, 256):
        la = int(log[a])
        for b in range(1, 256):
            mul[a, b] = exp[la + int(log[b])]
    return exp, log, mul


EXP, LOG, MUL_TABLE = _build_tables()


def gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("Zero has no multiplicative inverse in GF(2^8)")
    return int(EXP[255 - int(LOG[a])])


def _cauchy_matrix(k: int, n: int) -> np.ndarray:
    """Systematic n x k generator matrix: I_k stacked on (n - k) x k Cauchy matrix."""
    mat = np.zeros((n, k), dtype=np.uint8)
    for j in range(k):
        mat[j, j] = 1
    for i in range(n - k):
        xi = k + i
        for j in range(k):
            mat[k + i, j] = gf_inv(xi ^ j)
    return mat


def _invert_matrix(mat: np.ndarray) -> np.ndarray:
    """Invert a k x k matrix over GF(2^8) using Gauss-Jordan elimination."""
    k = mat.shape[0]
    aug = np.hstack([mat.copy(), np.eye(k, dtype=np.uint8)])
    for col in range(k):
        pivot = next((r for r in range(col, k) if aug[r, col] != 0), None)
        if pivot is None:
            raise ValueError("Singular matrix in Reed-Solomon decoding")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]]
        inv_p = gf_inv(int(aug[col, col]))
        aug[col] = MUL_TABLE[inv_p, aug[col]]
        for r in range(k):
            if r != col and aug[r, col] != 0:
                factor = int(aug[r, col])
                aug[r] ^= MUL_TABLE[factor, aug[col]]
    return aug[:, k:]


def rs_encode(data: bytes, k: int, n: int) -> list[bytes]:
    """Disperse data into n equal-sized shards using systematic Cauchy RS(n, k)."""
    if not (1 <= k <= n <= 255):
        raise ValueError(f"Invalid RS parameters: k={k}, n={n}")
    rem = len(data) % k
    padded = data + (b"\x00" * (k - rem) if rem else b"")
    if not padded:
        padded = b"\x00" * k
    frag_len = len(padded) // k

    d_mat = np.frombuffer(padded, dtype=np.uint8).reshape(k, frag_len)
    shards = [d_mat[j].tobytes() for j in range(k)]

    gen = _cauchy_matrix(k, n)
    for r in range(k, n):
        acc = np.zeros(frag_len, dtype=np.uint8)
        for j in range(k):
            c = int(gen[r, j])
            if c:
                acc ^= MUL_TABLE[c, d_mat[j]]
        shards.append(acc.tobytes())
    return shards


def rs_decode(frags: list[bytes], indices: list[int], k: int, n: int, orig_len: int) -> bytes:
    """Reconstruct original bytes of length orig_len from any k distinct RS shards."""
    if not (1 <= k <= n <= 255):
        raise ValueError(f"Invalid RS parameters: k={k}, n={n}")
    if len(frags) < k or len(indices) < k:
        raise ValueError(f"Need at least {k} shards, got {len(frags)}")
    use_frags = frags[:k]
    use_idx = indices[:k]
    if len(set(use_idx)) != k or any(not (0 <= idx < n) for idx in use_idx):
        raise ValueError("Shard indices must be distinct and within [0, n)")

    frag_len = len(use_frags[0])
    if any(len(f) != frag_len for f in use_frags):
        raise ValueError("All fragments must have identical byte length")

    gen = _cauchy_matrix(k, n)
    inv = _invert_matrix(gen[use_idx, :])
    s_mat = np.vstack([np.frombuffer(f, dtype=np.uint8) for f in use_frags])

    out = np.zeros((k, frag_len), dtype=np.uint8)
    for j in range(k):
        acc = np.zeros(frag_len, dtype=np.uint8)
        for r in range(k):
            c = int(inv[j, r])
            if c:
                acc ^= MUL_TABLE[c, s_mat[r]]
        out[j] = acc
    return out.tobytes()[:orig_len]


def shamir_split(secret: bytes, k: int, n: int) -> list[tuple[int, bytes]]:
    """Split secret byte-wise into n Shamir shares over GF(2^8) with threshold k."""
    if not (1 <= k <= n <= 255):
        raise ValueError(f"Invalid Shamir parameters: k={k}, n={n}")
    if not secret:
        raise ValueError("Secret must be non-empty")
    s_arr = np.frombuffer(secret, dtype=np.uint8)
    length = len(s_arr)

    if k == 1:
        return [(x, secret) for x in range(1, n + 1)]

    coeffs = np.frombuffer(
        secrets.token_bytes((k - 1) * length), dtype=np.uint8
    ).reshape(k - 1, length)

    shares: list[tuple[int, bytes]] = []
    for x in range(1, n + 1):
        y = coeffs[-1].copy()
        for c in reversed(coeffs[:-1]):
            y = MUL_TABLE[x, y] ^ c
        y = MUL_TABLE[x, y] ^ s_arr
        shares.append((x, y.tobytes()))
    return shares


def shamir_recover(shares: list[tuple[int, bytes]], k: int) -> bytes:
    """Reconstruct secret from at least k Shamir shares using Lagrange interpolation."""
    if len(shares) < k:
        raise ValueError(f"Need at least {k} shares, got {len(shares)}")
    use = shares[:k]
    xs = [s[0] for s in use]
    if len(set(xs)) != k or any(not (1 <= x <= 255) for x in xs):
        raise ValueError("Share x-coordinates must be distinct and in [1, 255]")
    length = len(use[0][1])
    if any(len(s[1]) != length for s in use):
        raise ValueError("All shares must have equal byte length")

    if k == 1:
        return use[0][1]

    out = np.zeros(length, dtype=np.uint8)
    for i, (xi, yi_bytes) in enumerate(use):
        num = 1
        den = 1
        for j, (xj, _) in enumerate(use):
            if i != j:
                num = int(MUL_TABLE[num, xj])
                den = int(MUL_TABLE[den, xi ^ xj])
        weight = int(MUL_TABLE[num, gf_inv(den)])
        yi = np.frombuffer(yi_bytes, dtype=np.uint8)
        out ^= MUL_TABLE[weight, yi]
    return out.tobytes()
