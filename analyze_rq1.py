"""
RQ1: unadjusted two-stage fixed-X knockoff+ on saved simulation data.

Run from the project folder:
python analyze_rq1.py --data simulation_data_main --output results_rq1 --limit 1000
"""
import argparse
import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.linalg import eigh, qr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lars_path
from threadpoolctl import threadpool_limits


def normalize_columns(X):
    """Center and give each column unit Euclidean norm within its split."""
    centered = X - X.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    if np.any(norms <= 1e-12):
        raise ValueError("A predictor has zero or nearly zero variation.")
    return centered / norms


def entry_scores(X, y):
    """Largest penalty at which a coefficient enters the ordinary LASSO path.

    At the entry knot a coefficient is still zero, becoming nonzero in the
    following segment. Use the PREVIOUS knot, rather than the first knot
    where the coefficient has a numerically nonzero value.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        alphas, _, coefficients = lars_path(
            X, y - y.mean(), method="lasso", max_iter=5000,
            alpha_min=0.0, return_path=True,
        )
    # LARS may stop at a numerical OLS endpoint slightly above zero.
    # Require a negligible terminal score and fail on substantial truncation.
    if alphas[-1] > 1e-6 * max(1.0, alphas[0]):
        raise RuntimeError("LASSO path did not reach zero penalty.")
    scores = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        knots = np.flatnonzero(np.abs(coefficients[j]) > 1e-10)
        if knots.size:
            scores[j] = alphas[max(0, knots[0] - 1)]
    return scores


def make_knockoffs(X):
    """Equicorrelated fixed-X construction for centered unit-norm columns.

    Keep the knockoff columns centered as well, treating an intercept as a
    nuisance term. Therefore require n >= 2*k + 1.
    """
    n, k = X.shape
    if n < 2 * k + 1:
        raise ValueError(f"Need n >= 2*k+1 after centering: n={n}, k={k}")
    G = X.T @ X
    eigenvalues, eigenvectors = eigh(G)
    if eigenvalues[0] <= 1e-10:
        raise ValueError("Screened held-out design is numerically rank deficient.")
    inverse = (eigenvectors / eigenvalues) @ eigenvectors.T
    # Small margin keeps the square-root matrix positive definite numerically.
    s = 0.99 * min(1.0, 2.0 * eigenvalues[0])
    remainder = 2.0 * s * np.eye(k) - s**2 * inverse
    values, vectors = eigh(remainder)
    if values[0] < -1e-8:
        raise ValueError("Knockoff square-root matrix is not positive semidefinite.")
    C = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    # Deterministic complement uses X only, never the held-out response.
    basis, _ = qr(np.column_stack((np.ones(n), X)), mode="full")
    U = basis[:, k + 1:2 * k + 1]
    knockoff = X @ (np.eye(k) - s * inverse) + U @ C
    np.testing.assert_allclose(knockoff.T @ knockoff, G, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(X.T @ knockoff, G - s*np.eye(k),
                               atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(knockoff.mean(axis=0), 0, atol=1e-10)
    return knockoff


def knockoff_plus(W, q):
    for threshold in np.unique(np.abs(W[W != 0])):
        estimate = (1 + np.count_nonzero(W <= -threshold)) / max(
            1, np.count_nonzero(W >= threshold))
        if estimate <= q:
            return np.flatnonzero(W >= threshold), float(threshold)
    return np.empty(0, dtype=int), float("inf")


def analyze_file(path, k, q):
    """Analyze 9 signal profiles x 6 error scenarios without rescaling."""
    rows = []
    with np.load(path) as data:
        X = data["X"]
        I1, I2 = data["screen_idx"], data["heldout_idx"]
        X1 = normalize_columns(X[I1])
        # Normalize held-out columns before constructing knockoffs.
        X2 = normalize_columns(X[I2])
        for config, name in enumerate(data["signal_configurations"]):
            truth = np.flatnonzero(data["support"][config])
            profile = str(data["profile_names"][config])
            for scenario, scenario_name in enumerate(data["scenario_names"]):
                y = data["y"][config, scenario]
                screening_scores = entry_scores(X1, y[I1])
                eligible = np.flatnonzero(screening_scores > 0)
                if eligible.size < k:
                    raise RuntimeError("Fewer than k distinct predictors entered screening.")
                order = np.argsort(-screening_scores[eligible], kind="stable")
                screened = eligible[order[:k]]
                retained_X = X2[:, screened]
                knockoff = make_knockoffs(retained_X)
                Z = entry_scores(np.column_stack((retained_X, knockoff)), y[I2])
                delta = Z[:k] - Z[k:]
                # Numerical ties are treated symmetrically.
                tied = np.isclose(Z[:k], Z[k:], atol=1e-12, rtol=1e-10)
                W = np.maximum(Z[:k], Z[k:]) * np.sign(delta)
                W[tied] = 0
                local_selected, threshold = knockoff_plus(W, q)
                # Map the selected positions BACK to original predictor indices.
                selected = screened[local_selected]
                tp = np.intersect1d(selected, truth).size
                screened_tp = np.intersect1d(screened, truth).size
                fp = selected.size - tp
                rows.append({
                    "rho": float(data["rho"]), "replicate": int(data["replicate"]),
                    "s": int(truth.size), "profile": profile,
                    "scenario": str(scenario_name), "k": k, "q": q,
                    "n_selected": int(selected.size), "true_positives": int(tp),
                    "false_positives": int(fp), "screened_true": int(screened_tp),
                    "fdp": fp / max(1, selected.size), "tpr": tp / truth.size,
                    "screen_loss": (truth.size-screened_tp)/truth.size,
                    "knockoff_loss": (screened_tp-tp)/truth.size,
                    "threshold": threshold,
                    "screened_columns": json.dumps(screened.tolist()),
                    "selected_columns": json.dumps(selected.tolist()),
                })
    return rows


def save_csv(path, rows):
    """Atomic result checkpoints: an interrupted file is never a completed unit."""
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(files, output):
    groups = defaultdict(list)
    for file in files:
        with file.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = tuple(row[c] for c in ("rho", "s", "profile", "scenario", "k", "q"))
                groups[key].append(row)
    summaries = []
    for key, observations in sorted(groups.items()):
        result = dict(zip(("rho", "s", "profile", "scenario", "k", "q"), key))
        result["B"] = len(observations)
        for column, label in (("fdp", "FDR"), ("tpr", "Power"),
                              ("screen_loss", "screen_loss"),
                              ("knockoff_loss", "knockoff_loss")):
            values = np.array([float(r[column]) for r in observations])
            result[label] = float(values.mean())
            result[label+"_MCSE"] = (
                float(values.std(ddof=1)/np.sqrt(len(values)))
                if len(values) > 1 else float("nan"))
        summaries.append(result)
    save_csv(output / "rq1_summary.csv", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("simulation_data_main"))
    parser.add_argument("--output", type=Path, default=Path("results_rq1"))
    parser.add_argument("--k", type=int, default=70)
    parser.add_argument("--q", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=1000,
                        help="Number of replicate files to analyze PER rho.")
    args = parser.parse_args()
    if args.k < 1 or args.limit < 1 or not 0 < args.q < 1:
        parser.error("Require positive k/limit and 0 < q < 1.")
    folders = sorted(args.data.glob("rho_*"))
    if not folders:
        raise FileNotFoundError(f"No rho folders in {args.data.resolve()}")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {"data": str(args.data.resolve()), "k": args.k, "q": args.q,
                "preprocessing": "split-specific centering and unit column norm",
                "knockoffs": "equicorrelated; s=0.99*min(1,2*lambda_min)",
                "statistic": "ordinary LASSO signed maximum entry",
                "numpy": np.__version__, "scipy": scipy.__version__,
                "sklearn": sklearn.__version__}
    metadata = args.output / "analysis_settings.json"
    if metadata.exists():
        if json.loads(metadata.read_text()) != settings:
            raise ValueError("Output settings differ; choose another output folder.")
    else:
        metadata.write_text(json.dumps(settings, indent=2))
    completed = []
    with threadpool_limits(limits=1):
        for folder in folders:
            files = sorted(folder.glob("replicate_*.npz"))[:args.limit]
            if len(files) < args.limit:
                raise ValueError(f"{folder}: requested {args.limit}, found {len(files)}.")
            destination = args.output / folder.name
            destination.mkdir(exist_ok=True)
            for position, file in enumerate(files, start=1):
                result = destination / (file.stem + ".csv")
                if not result.exists():
                    # Fail visibly on numerical errors; do not silently drop replicates.
                    save_csv(result, analyze_file(file, args.k, args.q))
                completed.append(result)
                print(f"{folder.name}: {position}/{len(files)} complete", flush=True)
    summarize(completed, args.output)
    print(f"Summary saved to {args.output / 'rq1_summary.csv'}")


if __name__ == "__main__":
    main()
