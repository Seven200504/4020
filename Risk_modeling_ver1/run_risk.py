"""Run reproducible monthly covariance experiments and regenerate the report."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
from src.config import OUT, DATA, SCORES, SEED
from src.data import load_inputs, make_cases
from src.evaluation import tune_factor, evaluate, summarize, rank_methods, paired_bootstrap
from src.simulation import run_simulation
from src.reporting import plot_results, write_report

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()

def save_csv(frame, name):
    frame.to_csv(OUT/name, index=False)

def run(repetitions=100):
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading ver7 scores and reproducing returns...", flush=True)
    scores, returns, difference = load_inputs()
    cases = make_cases(scores, returns)
    params, grid = tune_factor(cases)
    save_csv(grid, "factor_grid.csv")
    print(f"Main: frozen factor parameters {params}", flush=True)
    forecasts, matrix, spectrum = evaluate(cases, params, OUT/"covariances")
    summary = summarize(forecasts)
    ranks = rank_methods(summary)
    paired = paired_bootstrap(forecasts)
    for frame, name in [(forecasts, "forecasts.csv"), (matrix, "matrix_diagnostics.csv"),
                        (spectrum, "last_spectrum.csv"), (summary, "summary.csv"),
                        (ranks, "method_ranks.csv"), (paired, "paired_delta_qlike.csv"),
                        (summarize(forecasts, yearly=True), "yearly_summary.csv")]:
        save_csv(frame, name)
    print("Main evaluation complete.", flush=True)

    robust_forecasts, robust_summary, robust_ranks, robust_matrix, robust_grids = [], [], [], [], []
    coverage, robust_params = [], {}
    for window in (60, 120):
        experiment = f"common120_window{window}"
        common = make_cases(scores, returns, window=window, common120=True)
        parameters, tuning = tune_factor(common)
        robust_params[experiment] = parameters
        tuning["experiment"] = experiment
        robust_grids.append(tuning)
        predictions, diagnostics, _ = evaluate(common, parameters)
        statistics = summarize(predictions)
        rankings = rank_methods(statistics)
        for frame in (predictions, diagnostics, statistics, rankings):
            frame["experiment"] = experiment
        robust_forecasts.append(predictions)
        robust_matrix.append(diagnostics)
        robust_summary.append(statistics)
        robust_ranks.append(rankings)
        if window == 60:
            coverage = [dict(month=c["month"], n_assets=len(c["assets"])) for c in common]
        print(f"Robustness {experiment}: {parameters}", flush=True)
    robust = pd.concat(robust_ranks, ignore_index=True)
    for frames, name in [(robust_forecasts, "robust_forecasts.csv"),
                         (robust_summary, "robust_summary.csv"),
                         (robust_matrix, "robust_matrix_diagnostics.csv"),
                         (robust_grids, "robust_factor_grid.csv")]:
        save_csv(pd.concat(frames, ignore_index=True), name)
    save_csv(robust, "robust_method_ranks.csv")
    save_csv(pd.DataFrame(coverage), "robust_coverage.csv")

    simulation_raw, simulation = run_simulation(repetitions)
    save_csv(simulation_raw, "simulation_raw.csv")
    save_csv(simulation, "simulation_summary.csv")
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_executable": sys.executable, "python_version": platform.python_version(),
        "packages": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
        "seed": SEED, "simulation_repetitions": repetitions,
        "return_max_difference": difference, "factor_parameters": params,
        "robust_factor_parameters": robust_params,
        "robust_universe": {"min": min(x["n_assets"] for x in coverage),
                            "max": max(x["n_assets"] for x in coverage)},
        "period_month_counts": forecasts.groupby("period").month.nunique().to_dict(),
        "input_sha256": {str(path): sha256(path) for path in
                          (SCORES, DATA/"daily_adj_close_post_20260630.pkl")},
        "code_sha256": {str(path.relative_to(Path(__file__).parent)): sha256(path)
                        for path in sorted((Path(__file__).parent/"src").glob("*.py"))},
        "covariance_scale": "monthly simple-return covariance, denominator T-1",
        "portfolio_selection": "EW plus A/B/C/D top20 and long20-short20",
        "qis_reference": "oledoit/covShrinkage QIS.m version 01/2024",
        "selection_rule": "validation average per-portfolio QLIKE rank; bias; simplicity",
        "bootstrap": {"block_months": 6, "draws": 1000},
    }
    (OUT/"run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    plot_results(forecasts, summary, ranks, spectrum, simulation)
    write_report(manifest, params, forecasts, summary, ranks, matrix, paired, robust, simulation)
    print("Finished. Results: " + str(OUT), flush=True)
    print(ranks.to_string(index=False), flush=True)

def refresh_report():
    """Regenerate presentation from frozen experiment outputs without refitting."""
    manifest = json.loads((OUT/"run_manifest.json").read_text(encoding="utf-8"))
    read = lambda name: pd.read_csv(OUT/name)
    forecasts, summary = read("forecasts.csv"), read("summary.csv")
    ranks, spectrum = read("method_ranks.csv"), read("last_spectrum.csv")
    simulation = read("simulation_summary.csv")
    plot_results(forecasts, summary, ranks, spectrum, simulation)
    write_report(manifest, manifest["factor_parameters"], forecasts, summary, ranks,
                 read("matrix_diagnostics.csv"), read("paired_delta_qlike.csv"),
                 read("robust_method_ranks.csv"), simulation)
    manifest["report_generated_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["reporting_source_sha256"] = sha256(Path(__file__).parent/"src"/"reporting.py")
    (OUT/"run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print("Report and figures refreshed from frozen experiments.", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation-repetitions", type=int, default=100)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.simulation_repetitions < 2:
        parser.error("At least two simulation repetitions are required.")
    if args.report_only:
        refresh_report()
    else:
        run(args.simulation_repetitions)
