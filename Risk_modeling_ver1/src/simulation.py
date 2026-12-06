"""Known covariance experiments, separate from retrospective real-data proxies."""
import numpy as np
import pandas as pd
from .config import SEED, METHODS
from .estimators import estimate_covariance

def run_simulation(repetitions=100):
    rng = np.random.default_rng(SEED)
    n = 100
    variances = np.geomspace(.0004, .01, n)
    loadings = rng.normal(0, .025, (n, 3))
    truths = {
        "identity": .0025*np.eye(n),
        "heterogeneous_diagonal": np.diag(variances),
        "three_factor": loadings@loadings.T + np.diag(variances),
    }
    rows = []
    for structure, truth in truths.items():
        chol = np.linalg.cholesky(truth)
        for distribution in ("gaussian", "t5"):
            for window in (60, 120):
                for repetition in range(repetitions):
                    x = rng.standard_normal((window, n)) @ chol.T
                    if distribution == "t5":
                        # Common radial scale per observation; covariance remains truth.
                        x *= np.sqrt(3/rng.chisquare(5, size=window))[:, None]
                    for method in METHODS:
                        estimate, diag = estimate_covariance(x, method, {"k": 3, "alpha": .5})
                        loss = np.linalg.norm(estimate-truth, "fro") / np.linalg.norm(truth, "fro")
                        rows.append(dict(structure=structure, distribution=distribution,
                                         window=window, repetition=repetition, method=method,
                                         relative_frobenius=loss,
                                         relative_squared_frobenius=loss*loss,
                                         condition_number=diag["condition_number"]))
                print(f"Simulation {structure}/{distribution}/T={window}: {repetitions} repeats",
                      flush=True)
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["structure", "distribution", "window", "method"]).agg(
        mean_relative_frobenius=("relative_frobenius", "mean"),
        std_relative_frobenius=("relative_frobenius", "std"),
        mean_relative_squared_frobenius=("relative_squared_frobenius", "mean"),
        repetitions=("repetition", "count")).reset_index()
    summary["se_relative_frobenius"] = summary.std_relative_frobenius / np.sqrt(summary.repetitions)
    return raw, summary
