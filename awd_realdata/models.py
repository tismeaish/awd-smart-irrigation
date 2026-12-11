"""24-hour soil-moisture forecasters, all behind one interface:

    model.fit(ctx, train_origins)
    model.predict(ctx, origins, fc, pump_plan=None) -> array (n_origins, 24)
        absolute VWC forecasts for t+1 .. t+24

`ctx` bundles the hourly frame, its state-feature frames, the observed
weather (oracle) and the forecasts used for TRAINING. By default the direct
models train on noisy forecasts from a different random seed than the test
forecasts ("train like you deploy"): a model trained on perfect weather learns
to over-trust the rain forecast and degrades when real forecasts are wrong.

Models:
  1 Persistence           y(t+k) = y(t)
  2 ARIMAX                SARIMAX(2,1,1) with exog ETc, rain, pump
  3 WaterBalance-OLS      one-step physics-shaped linear regression,
                          rolled out recursively 24 h (the "simple regression")
  4 Ridge-direct          one ridge model per horizon on the lean features
  5 XGBoost-direct        one global gradient-boosted model over (origin, k)
  6 LSTM / 7 TCN          past-window encoder + future-exog decoder (PyTorch)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import HORIZON_FEATURES, build_direct, future_pump_matrix

H = C.FORECAST_HORIZON_H


@dataclass
class Context:
    h: pd.DataFrame
    state_lean: pd.DataFrame
    state_sink: pd.DataFrame
    fc_oracle: dict        # observed weather (perfect forecast)
    fc_train: dict         # forecasts the models are trained on


def _train_origins_for(train_origins):
    return np.asarray(train_origins)


# --------------------------------------------------------------------------
class Persistence:
    name = "1_Persistence"

    def fit(self, ctx, train_origins):
        return self

    def predict(self, ctx, origins, fc, pump_plan=None):
        return np.repeat(ctx.h["sm"].values[origins][:, None], H, axis=1)


# --------------------------------------------------------------------------
class WaterBalanceOLS:
    """dSM(t->t+1) = b0 + b1*SM_t + b2*ETc_{t+1} + b3*rain_{t+1} + b4*rain_t
                     + b5*pump_{t+1} + b6*pump_t
    Each coefficient is a physical quantity (drainage/redistribution rate,
    %VWC per mm of crop ET, %VWC per mm rain, %VWC per pump-minute), which is
    what makes this model defensible on a 90-day, single-site dataset."""

    name = "3_WaterBalance_OLS"
    cols = ["sm", "etc_n", "rain_n", "rain", "pump_n", "pump"]
    clip_lo, clip_hi = 5.0, C.VWC_SATURATION + 5

    def _design(self, h):
        d = pd.DataFrame({
            "sm": h["sm"].values,
            "etc_n": h["etc"].shift(-1).values,
            "rain_n": h["rain"].shift(-1).values,
            "rain": h["rain"].values,
            "pump_n": h["pump_min"].shift(-1).values,
            "pump": h["pump_min"].values,
        })
        y = h["sm"].shift(-1).values - h["sm"].values
        return d, y

    def fit(self, ctx, train_origins):
        d, y = self._design(ctx.h)
        last = int(np.max(train_origins)) + H
        idx = np.arange(0, min(last, len(y) - 1))
        self.lr = LinearRegression().fit(d.iloc[idx][self.cols], y[idx])
        resid = y[idx] - self.lr.predict(d.iloc[idx][self.cols])
        self.resid_sd = float(np.std(resid))
        return self

    @property
    def coefficients(self):
        return dict(intercept=self.lr.intercept_, **dict(zip(self.cols, self.lr.coef_)))

    def rollout(self, sm0, rain_prev, pump_prev, fc_etc, fc_rain, pump_plan):
        b = self.lr.coef_
        b0 = self.lr.intercept_
        sm = np.asarray(sm0, float).copy()
        out = np.empty((len(sm), fc_etc.shape[1]))
        rp, pp = np.asarray(rain_prev, float), np.asarray(pump_prev, float)
        for k in range(fc_etc.shape[1]):
            r, e, p = np.nan_to_num(fc_rain[:, k]), np.nan_to_num(fc_etc[:, k]), pump_plan[:, k]
            sm = sm + b0 + b[0] * sm + b[1] * e + b[2] * r + b[3] * rp + b[4] * p + b[5] * pp
            sm = np.clip(sm, self.clip_lo, self.clip_hi)
            out[:, k] = sm
            rp, pp = r, p
        return out

    def predict(self, ctx, origins, fc, pump_plan=None):
        h = ctx.h
        if pump_plan is None:
            pump_plan = future_pump_matrix(h)
        return self.rollout(h["sm"].values[origins], h["rain"].values[origins],
                            h["pump_min"].values[origins], fc["etc"][origins],
                            fc["rain"][origins], pump_plan[origins])


# --------------------------------------------------------------------------
class _DirectBase:
    feature_set = "lean"

    def _state(self, ctx):
        return ctx.state_lean if self.feature_set == "lean" else ctx.state_sink

    def _features(self, ctx):
        return list(self._state(ctx).columns) + HORIZON_FEATURES


class RidgeDirect(_DirectBase):
    name = "4_Ridge_direct"

    def fit(self, ctx, train_origins):
        X = build_direct(ctx.h, train_origins, self._state(ctx), ctx.fc_train)
        self.cols = [c for c in self._features(ctx) if c != "k"]
        self.models = {}
        for k in range(1, H + 1):
            m = X["k"] == k
            self.models[k] = make_pipeline(StandardScaler(), Ridge(alpha=3.0)).fit(
                X.loc[m, self.cols], X.loc[m, "y_delta"])
        return self

    def predict_rows(self, X):
        pred = np.zeros(len(X))
        for k, mdl in self.models.items():
            m = (X["k"] == k).values
            pred[m] = mdl.predict(X.loc[m, self.cols])
        return pred

    def predict(self, ctx, origins, fc, pump_plan=None):
        X = build_direct(ctx.h, origins, self._state(ctx), fc, pump_plan, with_target=False)
        pred = self.predict_rows(X)
        base = ctx.h["sm"].values[origins]
        return base[:, None] + pred.reshape(len(origins), H)


class XGBDirect(_DirectBase):
    name = "5_XGBoost_direct"

    def __init__(self, feature_set="lean", **params):
        self.feature_set = feature_set
        self.params = dict(n_estimators=1500, max_depth=4, learning_rate=0.03,
                           subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                           reg_lambda=2.0, random_state=C.SEED, n_jobs=-1,
                           early_stopping_rounds=60, eval_metric="mae")
        self.params.update(params)
        if feature_set != "lean":
            self.name = f"5b_XGBoost_direct_{feature_set}"

    def fit(self, ctx, train_origins):
        from xgboost import XGBRegressor

        tr = np.asarray(train_origins)
        n_val = max(int(len(tr) * 0.15), 48)
        fit_o, val_o = tr[:-n_val - H], tr[-n_val:]   # H-hour gap: no overlap
        self.cols = self._features(ctx)
        Xf = build_direct(ctx.h, fit_o, self._state(ctx), ctx.fc_train)
        Xv = build_direct(ctx.h, val_o, self._state(ctx), ctx.fc_train)
        self.model = XGBRegressor(**self.params)
        self.model.fit(Xf[self.cols], Xf["y_delta"], eval_set=[(Xv[self.cols], Xv["y_delta"])],
                       verbose=False)
        return self

    def predict_rows(self, X):
        return self.model.predict(X[self.cols])

    def predict(self, ctx, origins, fc, pump_plan=None):
        X = build_direct(ctx.h, origins, self._state(ctx), fc, pump_plan, with_target=False)
        pred = self.predict_rows(X)
        base = ctx.h["sm"].values[origins]
        return base[:, None] + pred.reshape(len(origins), H)


# --------------------------------------------------------------------------
class ARIMAX:
    name = "2_ARIMAX"
    exog_cols = ["etc", "rain", "pump_min"]

    def __init__(self, order=(2, 1, 1)):
        self.order = order

    def fit(self, ctx, train_origins):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        end = int(np.max(train_origins)) + H
        h = ctx.h.iloc[:end]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = SARIMAX(h["sm"].values, exog=h[self.exog_cols].values,
                               order=self.order).fit(disp=False, maxiter=200)
        return self

    def predict(self, ctx, origins, fc, pump_plan=None):
        h = ctx.h
        if pump_plan is None:
            pump_plan = future_pump_matrix(h)
        sm, ex = h["sm"].values, h[self.exog_cols].values
        out = np.empty((len(origins), H))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i, t in enumerate(origins):
                r = self.res.apply(sm[:t + 1], exog=ex[:t + 1])
                fx = np.column_stack([np.nan_to_num(fc["etc"][t]), np.nan_to_num(fc["rain"][t]),
                                      pump_plan[t]])
                out[i] = r.forecast(H, exog=fx)
        return out


# --------------------------------------------------------------------------
PAST_COLS = ["sm", "etc", "rain", "pump_min", "temp", "rh"]
LOOKBACK = 48


class _TorchSeq:
    """Past window (48 h) -> encoder; future exog (24 h) -> flattened; MLP head
    outputs the 24 horizon deltas at once (no recursive error build-up)."""

    arch = "lstm"

    def __init__(self, max_epochs=80, patience=10, lr=1e-3, seed=C.SEED):
        self.max_epochs, self.patience, self.lr, self.seed = max_epochs, patience, lr, seed

    def _arrays(self, ctx, origins, fc, pump_plan):
        h = ctx.h
        if pump_plan is None:
            pump_plan = future_pump_matrix(h)
        P = h[PAST_COLS].values
        hr = h.index.hour.values
        hsin, hcos = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
        P = np.column_stack([P, hsin, hcos])
        past = np.stack([P[t - LOOKBACK + 1:t + 1] for t in origins])
        past[:, :, 0] -= h["sm"].values[origins][:, None]        # relative SM
        th = (hr[origins][:, None] + np.arange(1, H + 1)) % 24
        fut = np.stack([np.nan_to_num(fc["etc"][origins]), np.nan_to_num(fc["rain"][origins]),
                        pump_plan[origins], np.nan_to_num(fc["temp"][origins]),
                        np.nan_to_num(fc["rh"][origins]),
                        np.sin(2 * np.pi * th / 24), np.cos(2 * np.pi * th / 24)], axis=2)
        cur = h["sm"].values[origins][:, None]
        return past.astype(np.float32), fut.astype(np.float32), cur.astype(np.float32)

    def _net(self, n_past, n_fut):
        import torch.nn as nn

        arch = self.arch

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                hid = 32
                if arch == "lstm":
                    self.enc = nn.LSTM(n_past, hid, batch_first=True)
                else:
                    layers, ch = [], n_past
                    for d in (1, 2, 4, 8):
                        layers += [nn.ConstantPad1d((2 * d, 0), 0.0),
                                   nn.Conv1d(ch, hid, 3, dilation=d), nn.ReLU(), nn.Dropout(0.1)]
                        ch = hid
                    self.enc = nn.Sequential(*layers)
                self.fut = nn.Sequential(nn.Flatten(), nn.Linear(H * n_fut, hid), nn.ReLU())
                self.head = nn.Sequential(nn.Linear(2 * hid + 1, 64), nn.ReLU(),
                                          nn.Dropout(0.1), nn.Linear(64, H))

            def forward(self, past, fut, cur):
                if arch == "lstm":
                    _, (hN, _) = self.enc(past)
                    z = hN[-1]
                else:
                    z = self.enc(past.transpose(1, 2))[:, :, -1]
                return self.head(__import__("torch").cat([z, self.fut(fut), cur], 1))

        return Net()

    def fit(self, ctx, train_origins):
        import torch

        torch.manual_seed(self.seed)
        tr = np.asarray(train_origins)
        tr = tr[tr >= LOOKBACK]
        past, fut, cur = self._arrays(ctx, tr, ctx.fc_train, None)
        y = ctx.h["sm"].values[np.minimum(tr[:, None] + np.arange(1, H + 1), len(ctx.h) - 1)] \
            - ctx.h["sm"].values[tr][:, None]
        self.pm, self.ps = past.reshape(-1, past.shape[2]).mean(0), past.reshape(-1, past.shape[2]).std(0) + 1e-6
        self.fm, self.fs = fut.reshape(-1, fut.shape[2]).mean(0), fut.reshape(-1, fut.shape[2]).std(0) + 1e-6
        self.cm, self.cs = cur.mean(), cur.std() + 1e-6
        self.ys = float(np.std(y)) + 1e-6
        T = lambda a: torch.tensor(a, dtype=torch.float32)
        P, F, Cc, Y = T((past - self.pm) / self.ps), T((fut - self.fm) / self.fs), \
            T((cur - self.cm) / self.cs), T(y / self.ys)
        n_val = max(int(len(tr) * 0.15), 48)
        fit_i, val_i = np.arange(0, len(tr) - n_val - H), np.arange(len(tr) - n_val, len(tr))
        self.net = self._net(P.shape[2], F.shape[2])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        lossf = torch.nn.MSELoss()
        best, bad, best_state = np.inf, 0, None
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.max_epochs):
            self.net.train()
            perm = fit_i[torch.randperm(len(fit_i), generator=g).numpy()]
            for s in range(0, len(perm), 64):
                b = perm[s:s + 64]
                opt.zero_grad()
                loss = lossf(self.net(P[b], F[b], Cc[b]), Y[b])
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = lossf(self.net(P[val_i], F[val_i], Cc[val_i]), Y[val_i]).item()
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.epochs_run = ep + 1
        return self

    def predict(self, ctx, origins, fc, pump_plan=None):
        import torch

        past, fut, cur = self._arrays(ctx, np.asarray(origins), fc, pump_plan)
        T = lambda a: torch.tensor(a, dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            d = self.net(T((past - self.pm) / self.ps), T((fut - self.fm) / self.fs),
                         T((cur - self.cm) / self.cs)).numpy() * self.ys
        return cur + d


class LSTMSeq(_TorchSeq):
    name = "6_LSTM"
    arch = "lstm"


class TCNSeq(_TorchSeq):
    name = "7_TCN"
    arch = "tcn"
