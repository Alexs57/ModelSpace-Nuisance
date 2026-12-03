"""Condition-orbit geometry in model space, estimated from healthy data only.

  Standardizer              : per-coordinate standardization
  fit_whitener              : whitening by the within-condition healthy
                              covariance (pooled over units, Ledoit-Wolf)
  healthy_centroids         : one healthy centroid per condition (the orbit)
  nearest_centroid_center   : residual to the nearest centroid
                              (condition unobserved at test time)
  conditional_center        : residual to the measured condition's centroid
  condition_subspace, project_out : orbit span and the linear quotient
  displacement_diagnostics  : transversality of a fault displacement
"""
import numpy as np
from sklearn.covariance import LedoitWolf


class Standardizer:
    def fit(self, X):
        self.mu = X.mean(0)
        self.sd = np.clip(X.std(0), 1e-8, None)
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


def condition_subspace(Xh, cond, k=None):
    cents = np.stack([Xh[cond == c].mean(0) for c in np.unique(cond)])
    M = cents - cents.mean(0)
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    if k is None:
        k = cents.shape[0] - 1
    return Vt[:k].T                       # (d, k), orthonormal columns


def project_out(X, V):
    return X - (X @ V) @ V.T


def fit_whitener(Xh, cond, eps=1e-6):
    """Whiten by the pooled within-condition healthy covariance, which holds
    unit-to-unit variation and window noise. Distances are then in units of
    healthy repeatability."""
    resid = np.concatenate([Xh[cond == c] - Xh[cond == c].mean(0)
                            for c in np.unique(cond)])
    lw = LedoitWolf().fit(resid)
    lam, V = np.linalg.eigh(lw.covariance_)
    return V @ np.diag(1.0 / np.sqrt(np.clip(lam, eps, None))) @ V.T


def fit_whitener_tyler(Xh, cond, iters=200, tol=1e-8, eps=1e-6):
    """Tyler's M-estimator of scatter on within-condition residuals.
    Distribution-free within the elliptical family and exactly
    affine-equivariant, unlike Ledoit-Wolf shrinkage. Scale is fixed by
    trace = d, which does not affect AUROC."""
    resid = np.concatenate([Xh[cond == c] - Xh[cond == c].mean(0)
                            for c in np.unique(cond)])
    n, d = resid.shape
    S = np.cov(resid, rowvar=False)
    S *= d / np.trace(S)
    for _ in range(iters):
        lam, V = np.linalg.eigh(S)
        Sinv = V @ np.diag(1.0 / np.clip(lam, eps, None)) @ V.T
        q = np.clip(np.einsum("ij,jk,ik->i", resid, Sinv, resid), eps, None)
        S_new = (d / n) * (resid.T @ (resid / q[:, None]))
        S_new *= d / np.trace(S_new)
        delta = np.abs(S_new - S).max()
        S = S_new
        if delta < tol:
            break
    lam, V = np.linalg.eigh(S)
    return V @ np.diag(1.0 / np.sqrt(np.clip(lam, eps, None))) @ V.T


def nearest_centroid_center(X, cents):
    """Subtract the nearest healthy condition centroid; needs no condition
    label at test time."""
    C = np.stack([cents[k] for k in sorted(cents)])
    idx = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    return X - C[idx]


def healthy_centroids(Xh, cond):
    return {int(c): Xh[cond == c].mean(0) for c in np.unique(cond)}


def conditional_center(X, cond, cents):
    return X - np.stack([cents[int(c)] for c in cond])


def inside_fraction(d, V):
    """||P_V d|| / ||d||: fraction of displacement lying inside the condition
    orbit span. 0 = transverse to the orbit, 1 = inside its span."""
    return float(np.linalg.norm(V.T @ d) / (np.linalg.norm(d) + 1e-12))


def displacement_diagnostics(X, fault, cond, V, healthy_cents):
    """Per fault class: displacement from same-condition healthy centroid,
    averaged over conditions -> transversality + directional consistency."""
    out = {}
    for f in sorted(set(fault[fault != 0])):
        ds = []
        for c in sorted(set(cond)):
            m = (fault == f) & (cond == c)
            if m.sum() == 0:
                continue
            ds.append(X[m].mean(0) - healthy_cents[int(c)])
        D = np.stack(ds)
        d_mean = D.mean(0)
        Dn = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)
        C = Dn @ Dn.T
        n = C.shape[0]
        consistency = float((C.sum() - n) / (n * (n - 1))) if n > 1 else 1.0
        out[int(f)] = dict(
            inside_frac=inside_fraction(d_mean, V),
            angle_deg=float(np.degrees(np.arccos(
                np.clip(inside_fraction(d_mean, V), 0.0, 1.0)))),
            dir_consistency=consistency,
            norm=float(np.linalg.norm(d_mean)),
        )
    return out
