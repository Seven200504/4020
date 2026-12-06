"""Five estimators, monthly units and a common T-1 covariance scale."""
import numpy as np
from sklearn.covariance import LedoitWolf, OAS

def sample_covariance(returns):
    x = np.asarray(returns, dtype=float)
    x = x - x.mean(axis=0)
    return x.T @ x / (len(x) - 1)

def factor_target(sample, k):
    values, vectors = np.linalg.eigh(sample)
    systematic = (vectors[:, -k:] * values[-k:]) @ vectors[:, -k:].T
    # Only roundoff-sized negative residual variances may be clipped.
    specific = np.maximum(np.diag(sample - systematic), 0)
    return systematic + np.diag(specific)

def qis_covariance(returns):
    """Python adaptation of Ledoit/Wolf QIS.m (01/2024); see QIS_LICENSE.txt.

    Demean and use effective sample size n=T-1. Preserve the sample trace.
    Both nonsingular p<=n and singular p>n branches are retained.
    """
    x = np.asarray(returns, dtype=float)
    x = x - x.mean(axis=0)
    n, p = len(x) - 1, x.shape[1]
    c = p / n
    s = x.T @ x / n
    lam, u = np.linalg.eigh((s + s.T) / 2)
    # Centering implies p-n structural zero eigenvalues when p>n.
    inv = 1.0 / lam[max(0, p - n):]
    if not np.all(np.isfinite(inv)) or np.any(inv <= 0):
        raise ValueError("QIS needs positive non-structural eigenvalues.")
    h = min(c*c, 1/(c*c)) ** .35 / p ** .35
    lj = np.broadcast_to(inv[:, None], (len(inv), len(inv)))
    difference = lj - lj.T
    denominator = difference**2 + h*h*lj**2
    theta = np.mean(lj * difference / denominator, axis=0)
    htheta = np.mean(h * lj**2 / denominator, axis=0)
    atheta2 = theta**2 + htheta**2
    if p <= n:
        delta = 1 / ((1-c)**2*inv + 2*c*(1-c)*inv*theta
                     + c*c*inv*atheta2)
    else:
        delta0 = 1 / ((c-1) * inv.mean())
        delta = np.r_[np.repeat(delta0, p-n), 1/(inv*atheta2)]
    delta *= lam.sum() / delta.sum()
    return (u * delta) @ u.T

def diagnostics(covariance):
    eigenvalues = np.linalg.eigvalsh(covariance)
    tolerance = max(float(eigenvalues[-1]), 0) * len(eigenvalues) * np.finfo(float).eps
    rank = int(np.sum(eigenvalues > tolerance))
    return {
        "n_assets": len(eigenvalues), "rank": rank,
        "min_eigenvalue": float(eigenvalues[0]),
        "max_eigenvalue": float(eigenvalues[-1]),
        "condition_number": (float(eigenvalues[-1] / eigenvalues[0])
                             if rank == len(eigenvalues) else float("inf")),
        "trace": float(eigenvalues.sum()),
    }

def estimate_covariance(returns_window, method, params=None):
    """Return (covariance, diagnostics); input rows=time, columns=ordered assets.

    No diagonal jitter is added. params is only used for FACTOR (k, alpha).
    """
    x = np.asarray(returns_window, dtype=float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite T x N return matrix with T >= 2.")
    params = params or {}
    shrinkage = float("nan")
    k = None
    if method == "SCM":
        covariance = sample_covariance(x)
    elif method in ("LW", "OAS"):
        estimator = (LedoitWolf if method == "LW" else OAS)(store_precision=False).fit(x)
        covariance = estimator.covariance_ * len(x) / (len(x) - 1)
        shrinkage = float(estimator.shrinkage_)
    elif method == "FACTOR":
        k, shrinkage = int(params["k"]), float(params["alpha"])
        if not 0 < k < min(x.shape) or not 0 <= shrinkage <= 1:
            raise ValueError("Invalid factor count or shrinkage intensity.")
        sample = sample_covariance(x)
        covariance = (1-shrinkage)*sample + shrinkage*factor_target(sample, k)
    elif method == "QIS":
        covariance = qis_covariance(x)
    else:
        raise ValueError(f"Unknown method: {method}")
    covariance = (covariance + covariance.T) / 2
    diag = diagnostics(covariance)
    diag.update(shrinkage=shrinkage, k=k, observations=len(x))
    return covariance, diag
