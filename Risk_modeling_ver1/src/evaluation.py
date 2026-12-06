"""Portfolio losses, calibration, matrix diagnostics, and paired inference."""
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2
from scipy.special import xlogy
from .config import METHODS, K_GRID, ALPHA_GRID, SEED
from .estimators import sample_covariance, factor_target, estimate_covariance

def tune_factor(cases):
    rows = []
    val = [c for c in cases if c["period"] == "val"]
    for k in K_GRID:
        for alpha in ALPHA_GRID:
            losses = []
            standardized = []
            for c in val:
                s = sample_covariance(c["x"])
                covariance = (1-alpha)*s + alpha*factor_target(s, k)
                w = c["weights"]
                v = np.einsum("ij,jk,ik->i", w, covariance, w)
                e = w @ (c["actual"] - c["x"].mean(axis=0))
                losses.append(np.log(v) + e*e/v)
                standardized.append(e/np.sqrt(v))
            bias_error = np.abs(np.std(standardized, axis=0, ddof=1)-1).mean()
            rows.append(dict(k=k, alpha=alpha, qlike=float(np.mean(losses)),
                             mean_abs_bias_error=float(bias_error)))
    grid = pd.DataFrame(rows).sort_values(
        ["qlike", "mean_abs_bias_error", "k", "alpha"]).reset_index(drop=True)
    best = grid.iloc[0]
    return {"k": int(best.k), "alpha": float(best.alpha)}, grid

def evaluate(cases, params, covariance_dir=None):
    forecasts, matrix_rows, spectrum = [], [], []
    if covariance_dir is not None:
        covariance_dir.mkdir(parents=True, exist_ok=True)
    for c in cases:
        w = c["weights"]
        mean = c["x"].mean(axis=0)
        error = c["actual"] - mean
        e = w @ error
        archive = {"assets": np.asarray(c["assets"]), "month": c["month"],
                   "cutoff": c["cutoff"], "mean": mean,
                   "window": len(c["x"]), "factor_k": params["k"],
                   "factor_alpha": params["alpha"]}
        for method in METHODS:
            covariance, diag = estimate_covariance(c["x"], method, params)
            v = np.einsum("ij,jk,ik->i", w, covariance, w)
            if np.any(v <= 0):
                raise ValueError("A diagnostic portfolio has nonpositive variance.")
            sigma = np.sqrt(v)
            forecast_mean = w @ mean
            realized = w @ c["actual"]
            for i, name in enumerate(c["names"]):
                row = dict(month=c["month"], period=c["period"], method=method,
                           portfolio=name, mean=forecast_mean[i], realized=realized[i],
                           variance=v[i], error=e[i], squared_error_proxy=e[i]**2,
                           qlike=np.log(v[i])+e[i]**2/v[i],
                           variance_squared_loss=(v[i]-e[i]**2)**2,
                           standardized_error=e[i]/sigma[i])
                for confidence in (95, 99):
                    loss_var = -forecast_mean[i] + norm.ppf(confidence/100)*sigma[i]
                    row[f"var{confidence}"] = loss_var
                    row[f"hit{confidence}"] = int(-realized[i] > loss_var)
                forecasts.append(row)
            proxy_error = covariance - np.outer(error, error)
            matrix_rows.append(dict(month=c["month"], period=c["period"],
                                   method=method, **diag,
                                   frobenius_proxy=np.linalg.norm(proxy_error, "fro"),
                                   squared_frobenius_proxy=np.sum(proxy_error**2),
                                   normalized_squared_proxy=np.sum(proxy_error**2)/len(error)**2))
            if c is cases[-1]:
                spectrum.extend(dict(method=method, eigen_index=i+1, eigenvalue=value)
                                for i, value in enumerate(np.linalg.eigvalsh(covariance)))
            archive[method] = covariance
        if covariance_dir is not None:
            np.savez_compressed(covariance_dir / f'{c["month"]}.npz', **archive)
    return pd.DataFrame(forecasts), pd.DataFrame(matrix_rows), pd.DataFrame(spectrum)

def kupiec_pvalue(hits, n, probability=.05):
    observed = hits / n
    null_log = xlogy(hits, probability) + xlogy(n-hits, 1-probability)
    fit_log = xlogy(hits, observed) + xlogy(n-hits, 1-observed)
    return float(chi2.sf(max(0, 2*(fit_log-null_log)), 1))

def summarize(forecasts, yearly=False):
    keys = ["period", "method", "portfolio"]
    data = forecasts.copy()
    if yearly:
        data["year"] = data.month.str[:4].astype(int)
        keys.append("year")
    rows = []
    for key, g in data.groupby(keys):
        row = dict(zip(keys, key))
        row.update(n=len(g), qlike=g.qlike.mean(), mse=g.variance_squared_loss.mean(),
                   rmse=np.sqrt(g.variance_squared_loss.mean()),
                   bias=g.standardized_error.std(ddof=1),
                   mean_standardized_error=g.standardized_error.mean())
        for level in (95, 99):
            count = int(g[f"hit{level}"].sum())
            row.update({f"var{level}_hits": count, f"var{level}_rate": count/len(g)})
        row["var95_kupiec_p"] = kupiec_pvalue(row["var95_hits"], len(g))
        rows.append(row)
    return pd.DataFrame(rows)

def rank_methods(summary):
    data = summary.copy()
    data["rank"] = data.groupby(["period", "portfolio"]).qlike.rank(method="average")
    data["bias_distance"] = (data.bias-1).abs()
    rank = data.groupby(["period", "method"]).agg(
        mean_rank=("rank", "mean"), mean_qlike=("qlike", "mean"),
        mean_abs_bias_error=("bias_distance", "mean")).reset_index()
    rank["simplicity"] = rank.method.map({"SCM": 0, "LW": 1, "OAS": 2, "FACTOR": 3, "QIS": 4})
    return rank.sort_values(["period", "mean_rank", "mean_abs_bias_error", "simplicity"])

def paired_bootstrap(forecasts, draws=1000, block=6):
    """Circular month-block bootstrap; keep contemporaneous portfolio pairing."""
    rng = np.random.default_rng(SEED)
    rows = []
    for (period, portfolio), group in forecasts.groupby(["period", "portfolio"]):
        pivot = group.pivot(index="month", columns="method", values="qlike").sort_index()
        n = len(pivot)
        starts = rng.integers(0, n, size=(draws, int(np.ceil(n/block))))
        indices = ((starts[:, :, None]+np.arange(block)) % n).reshape(draws, -1)[:, :n]
        for method in METHODS[1:]:
            delta = (pivot[method]-pivot["SCM"]).to_numpy()
            means = delta[indices].mean(axis=1)
            low, high = np.quantile(means, [.025, .975])
            rows.append(dict(period=period, portfolio=portfolio, method=method,
                             delta_qlike=delta.mean(), ci_low=low, ci_high=high,
                             block_months=block, bootstrap_draws=draws))
    return pd.DataFrame(rows)
