"""The three drift detectors (paper, Methods: "Drift detectors"). Used by simulate.py.

Each compares one check (m samples) with the stream's reference (2,000 samples) and returns a statistic; a check
alarms when its statistic is above the detector's threshold.
  KS    the largest two-sample Kolmogorov-Smirnov distance across the 11 inputs
  MMD   the unbiased squared maximum mean discrepancy with a Gaussian kernel exp(-|a - b|^2 / (2 sigma^2)), sigma set
        by the median heuristic [13]
  C2ST  the classifier test, as in D3 [14, 15]: a ridge linear discriminant on the inputs and their squares, scored by
        two-fold cross-validated AUC for telling the check from the reference
MMD and C2ST use inputs standardised with the pre-drift pool's means and standard deviations.
"""
import zlib

import numpy as np

from settings import RIDGE


def standardisation(X_pool, name):
    """Means and standard deviations of the pre-drift pool's inputs, and the MMD bandwidth sigma: the median distance
    between 2,000 standardised pool records (the median heuristic)."""
    Xc = X_pool.astype(np.float64)
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-9
    r = np.random.default_rng([zlib.crc32(name.encode()), 77])        # ORIGINAL RUN: seed named after the world
    Z = (Xc[r.choice(len(Xc), 2000, replace=False)] - mu) / sd
    sq = (Z ** 2).sum(1)
    sigma = float(np.sqrt(np.median((sq[:, None] + sq[None, :] - 2 * Z @ Z.T)[np.triu_indices(len(Z), 1)])))
    return mu, sd, sigma


def ks_max(ref_sorted, C):
    """KS: the largest distance between the reference's and the check's empirical distribution functions, over inputs."""
    n, m = ref_sorted.shape[1], len(C)
    best = 0.0
    for j in range(C.shape[1]):
        c = np.sort(C[:, j])
        v = np.concatenate([ref_sorted[j], c])                  # every value at which either function steps
        best = max(best, float(np.abs(np.searchsorted(ref_sorted[j], v, "right") / n
                                      - np.searchsorted(c, v, "right") / m).max()))
    return best


def kernel_sum(sq_a, Za, sq_b, Zb, g):
    """Sum of the Gaussian kernel over all pairs (one from a, one from b), in single precision as in the original."""
    K = sq_a[:, None] + sq_b[None, :] - np.float32(2.0) * (Za @ Zb.T)      # squared distances
    np.maximum(K, 0, out=K)
    K *= -g
    np.exp(K, out=K)
    return K.sum(dtype=np.float64)


class Reference:
    """A stream's reference, with what the detectors reuse for every check: sorted columns (KS), standardised values
    and the reference's own kernel term (MMD), and its random split into two halves (C2ST)."""

    def __init__(self, R, std, rng):
        mu, sd, sigma = std
        self.mu, self.sd, self.g = mu, sd, np.float32(1.0 / (2.0 * sigma ** 2))
        n = self.n = len(R)
        Z = (R.astype(np.float64) - mu) / sd
        self.sorted = np.ascontiguousarray(np.sort(R.astype(np.float64), axis=0).T)
        self.Z32 = Z.astype(np.float32)
        self.sq = (self.Z32 * self.Z32).sum(1)
        self.kxx = (kernel_sum(self.sq, self.Z32, self.sq, self.Z32, self.g) - n) / (n * (n - 1.0))   # no self-pairs
        F = np.hstack([Z, Z ** 2])
        perm = rng.permutation(n)
        self.halves = []
        for sel in (perm[:n // 2], perm[n // 2:]):
            Fh = F[sel]
            m = Fh.mean(0)
            self.halves.append((Fh, m, (Fh - m).T @ (Fh - m), len(sel)))


def lda_fold(train_half, test_half, F_train, F_test):
    """Fit the ridge linear discriminant on one half of the reference and of the check; return the AUC on the other halves."""
    _, m_ref, S_ref, n_ref = train_half
    m_chk = F_train.mean(0)
    Sw = (S_ref + (F_train - m_chk).T @ (F_train - m_chk)) / (n_ref + len(F_train) - 2)   # pooled within-class covariance
    w = np.linalg.solve(Sw + RIDGE * np.eye(len(m_chk)), m_chk - m_ref)
    s_ref = np.sort(test_half[0] @ w)
    s_chk = F_test @ w
    # AUC: share of (reference, check) pairs in which the check scores higher, ties counting half
    return (np.searchsorted(s_ref, s_chk, "left") + np.searchsorted(s_ref, s_chk, "right")).sum() / (2.0 * len(s_ref) * len(s_chk))


def statistics(ref, C, rng):
    """The three detectors' statistics for one check C (m x 11) against the reference."""
    m = len(C)
    ks = ks_max(ref.sorted, C.astype(np.float64))
    Z = (C.astype(np.float64) - ref.mu) / ref.sd
    Z32 = Z.astype(np.float32)
    sq = (Z32 * Z32).sum(1)
    kyy = (kernel_sum(sq, Z32, sq, Z32, ref.g) - m) / (m * (m - 1.0))
    kxy = kernel_sum(ref.sq, ref.Z32, sq, Z32, ref.g) / (ref.n * m)
    F = np.hstack([Z, Z ** 2])
    perm = rng.permutation(m)
    c1, c2 = perm[:m // 2], perm[m // 2:]
    auc = 0.5 * (lda_fold(ref.halves[0], ref.halves[1], F[c1], F[c2]) + lda_fold(ref.halves[1], ref.halves[0], F[c2], F[c1]))
    return ks, ref.kxx + kyy - 2.0 * kxy, auc
