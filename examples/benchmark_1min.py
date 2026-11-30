"""Reproducible 1-minute benchmark snippet: AdaSigBoost vs LightGBM vs DWT+LightGBM."""

from __future__ import annotations

import time

from sklearn.metrics import r2_score, root_mean_squared_error

from adasigboost import AdaSigBoostRegressor
from adasigboost.interpretability import compute_mode_deletion_auc
from benchmarks.baselines import RawGBDTBaseline, StaticDecompGBDTBaseline
from benchmarks.synthetic import generate_synthetic_benchmark


def main() -> None:
    ds = generate_synthetic_benchmark(n_samples=600, signal_length=512, snr_db=15.0, seed=42)
    X_tr, y_tr = ds.X[:400], ds.y[:400]
    X_te, y_te = ds.X[400:], ds.y[400:]

    models = {
        "AdaSigBoost": AdaSigBoostRegressor(
            n_estimators=22,
            n_modes=6,
            learning_rate=0.16,
            max_depth=4,
            lambda1=1.5,
            n_filter_steps=6,
            use_bic_stopping=False,
            random_state=42,
        ),
        "LightGBM (Raw)": RawGBDTBaseline(
            backend="lightgbm", task="regression", n_estimators=120, max_depth=4, random_state=42
        ),
        "DWT+LightGBM": StaticDecompGBDTBaseline(
            decomp="dwt", gbdt="lightgbm", task="regression", n_estimators=120, max_depth=4, random_state=42
        ),
    }

    print(f"{'Model':20s} | {'Fit(s)':>7s} | {'Infer(ms/ex)':>12s} | {'Test RMSE':>9s} | {'Test R^2':>8s}")
    print("-" * 68)
    for name, mdl in models.items():
        t0 = time.perf_counter()
        mdl.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        preds = mdl.predict(X_te)
        inf_ms = 1000.0 * (time.perf_counter() - t1) / len(X_te)
        rmse = root_mean_squared_error(y_te, preds)
        r2 = r2_score(y_te, preds)
        print(f"{name:20s} | {fit_s:7.2f} | {inf_ms:12.3f} | {rmse:9.4f} | {r2:8.4f}")

    asb = models["AdaSigBoost"]
    del_res = compute_mode_deletion_auc(
        asb, X_te, y_te, metric_fn=lambda yt, F: r2_score(yt, F[:, 0])
    )
    print(f"\nAdaSigBoost Mode Deletion R^2 AUC (lower = sharper causal drop): {del_res['deletion_auc']:.4f}")


if __name__ == "__main__":
    main()
