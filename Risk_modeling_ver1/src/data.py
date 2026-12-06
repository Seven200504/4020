"""Read ver7's published scores and reproduce its monthly-return convention."""
import numpy as np
import pandas as pd
from .config import DATA, SCORES, PERIODS

def load_inputs():
    scores = pd.read_csv(SCORES, dtype={"asset": str})
    scores["month"] = pd.PeriodIndex(scores["month"], freq="M")
    if scores.duplicated(["version", "month", "asset"]).any():
        raise ValueError("Duplicate score rows.")
    prices = pd.read_pickle(DATA / "daily_adj_close_post_20260630.pkl")
    last = prices.resample("ME").last()
    valid = last.notna()
    # Reproduce upstream suspension / terminal-price convention.
    p = last.ffill().where(valid.iloc[::-1].cummax().iloc[::-1])
    returns = p / p.shift(1) - 1
    returns.index = returns.index.to_period("M")
    mismatch = []
    for month, group in scores.groupby("month"):
        reference = group[group.version == "A"].sort_values("asset")
        assets = reference.asset.tolist()
        for _, version in group.groupby("version"):
            if sorted(version.asset) != assets:
                raise ValueError(f"Universe differs across versions at {month}.")
        actual = returns.loc[month, assets].to_numpy()
        if not np.isfinite(actual).all():
            raise ValueError(f"Missing realized returns at {month}.")
        mismatch.extend(np.abs(actual - reference["return"].to_numpy()))
    if max(mismatch) > 1e-10:
        raise ValueError("Returns do not match the published ver7 results.")
    return scores, returns, float(max(mismatch))

def portfolio_weights(month_scores, assets):
    """Nine identical test portfolios across the five covariance estimators."""
    weights = {"EW": np.ones(len(assets)) / len(assets)}
    position = {a: i for i, a in enumerate(assets)}
    for version, group in month_scores.groupby("version"):
        ordered = group[group.asset.isin(assets)].sort_values(
            ["score", "asset"], ascending=[False, True])
        top, bottom = ordered.asset.iloc[:20], ordered.asset.iloc[-20:]
        if len(assets) < 40:
            raise ValueError("Need >=40 assets for disjoint top/bottom 20 portfolios.")
        long = np.zeros(len(assets))
        spread = np.zeros(len(assets))
        for asset in top:
            long[position[asset]] = .05
            spread[position[asset]] = .05
        for asset in bottom:
            spread[position[asset]] = -.05
        weights[f"{version}_TOP20"] = long
        weights[f"{version}_LS20"] = spread
    names = list(weights)
    return names, np.stack([weights[name] for name in names])

def make_cases(scores, returns, window=60, common120=False):
    cases = []
    for month, group in scores.groupby("month"):
        period = group.period.unique()
        if len(period) != 1:
            raise ValueError("Inconsistent period labels.")
        period = period[0]
        start, end = PERIODS[period]
        if not pd.Period(start, "M") <= month <= pd.Period(end, "M"):
            raise ValueError("Unexpected evaluation month.")
        assets = sorted(group[group.version == "A"].asset)
        history = returns.loc[returns.index < month, assets]
        if common120:
            complete = history.tail(120).notna().all()
            assets = complete.index[complete].tolist()
        history = history[assets].tail(window)
        if len(history) != window or history.isna().any().any():
            raise ValueError(f"Incomplete {window}-month history at {month}.")
        names, weights = portfolio_weights(group, assets)
        cases.append(dict(month=str(month), period=period, assets=assets,
                          cutoff=str(history.index[-1]), x=history.to_numpy(),
                          actual=returns.loc[month, assets].to_numpy(),
                          names=names, weights=weights))
    return cases
