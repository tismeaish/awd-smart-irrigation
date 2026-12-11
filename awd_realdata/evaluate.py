"""Walk-forward evaluation for the 24-h forecasters.

Folds (expanding window, day-aligned):
    train days 1..45 -> test days 46..54, train 1..54 -> test 55..63, ... 5 folds
Training origins stop 24 h before the test block, so no training target
overlaps a test hour (the leakage the dataset authors warn about). Forecast
origins inside each test block are every 3 h (8 per day) -- 360 origins x 24
horizons = 8,640 scored points per model.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config as C
from .features import kitchen_sink_state_features, make_weather_forecast, state_features
from .models import LOOKBACK, Context

H = C.FORECAST_HORIZON_H


def make_context(h, train_on="noisy"):
    oracle = make_weather_forecast(h, "oracle")
    fc_train = oracle if train_on == "oracle" else make_weather_forecast(h, "noisy", seed=C.SEED + 1000)
    return Context(h=h, state_lean=state_features(h), state_sink=kitchen_sink_state_features(h),
                   fc_oracle=oracle, fc_train=fc_train)


def walk_forward_folds(h, first_train_days=45, test_days=9, n_folds=5, step_h=3):
    folds = []
    for f in range(n_folds):
        tr_end = (first_train_days + f * test_days) * 24          # first test hour
        te_end = min(tr_end + test_days * 24, len(h) - H)
        train_origins = np.arange(LOOKBACK, tr_end - H)
        test_origins = np.arange(tr_end, te_end, step_h)
        folds.append((train_origins, test_origins))
    return folds


def actual_matrix(h, origins):
    idx = np.asarray(origins)[:, None] + np.arange(1, H + 1)
    return h["sm"].values[idx]


def metrics(actual, pred, trigger=C.VWC_AWD_TRIGGER):
    err = pred - actual
    out = {
        "MAE": np.mean(np.abs(err)),
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "WMAPE_%": np.sum(np.abs(err)) / np.sum(np.abs(actual)) * 100,
    }
    for k in (1, 3, 6, 12, 24):
        out[f"MAE_h{k}"] = np.mean(np.abs(err[:, k - 1]))
    # Decision-relevant skill: will the signal fall below the trigger in 24 h?
    a_ev = actual.min(axis=1) < trigger
    p_ev = pred.min(axis=1) < trigger
    tp = np.sum(a_ev & p_ev)
    prec = tp / max(p_ev.sum(), 1)
    rec = tp / max(a_ev.sum(), 1)
    out["trigger_F1"] = 2 * prec * rec / max(prec + rec, 1e-9)
    return out


def run_cv(ctx, model_factories, fc_eval, folds, verbose=True, trigger=C.VWC_AWD_TRIGGER):
    """Returns (per-fold metrics DataFrame, per-horizon MAE DataFrame, preds)."""
    rows, horizon_rows, preds = [], [], {}
    for name, factory in model_factories.items():
        all_err, all_act, all_pred = [], [], []
        t0 = time.time()
        for fi, (tr, te) in enumerate(folds):
            m = factory().fit(ctx, tr)
            p = m.predict(ctx, te, fc_eval)
            a = actual_matrix(ctx.h, te)
            rows.append({"model": name, "fold": fi + 1, **metrics(a, p, trigger)})
            all_act.append(a)
            all_pred.append(p)
        A, P = np.vstack(all_act), np.vstack(all_pred)
        preds[name] = (A, P, np.concatenate([te for _, te in folds]))
        horizon_rows.append(pd.Series(np.mean(np.abs(P - A), axis=0), index=range(1, H + 1), name=name))
        if verbose:
            print(f"  {name:32s} MAE={np.mean(np.abs(P - A)):.3f}  ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows), pd.DataFrame(horizon_rows).T, preds


def summarise(fold_df):
    agg = fold_df.drop(columns="fold").groupby("model").agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.sort_values("MAE_mean")


def permutation_importance_grouped(ctx, model, origins, fc, groups, n_rep=3, seed=C.SEED):
    """MAE increase when a feature group is shuffled across rows (test fold)."""
    from .features import build_direct

    rng = np.random.default_rng(seed)
    # 'k' must stay aligned with each row for per-horizon models; groups never include it
    X = build_direct(ctx.h, origins, model._state(ctx), fc)
    base = np.mean(np.abs(model.predict_rows(X) - X["y_delta"]))
    out = {}
    for g, cols in groups.items():
        incs = []
        for _ in range(n_rep):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].values[perm]
            incs.append(np.mean(np.abs(model.predict_rows(Xp) - X["y_delta"])) - base)
        out[g] = float(np.mean(incs))
    return pd.Series(out).sort_values(ascending=False), base
