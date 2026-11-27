"""모델 세 개와 Platt 보정. 모두 같은 학습셋에서 학습한다."""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from woe import WoETransformer

MODELS = ["A_logit_raw", "B_logit_woe", "C_catboost"]
LR_PARAMS = dict(C=1.0, solver="lbfgs", max_iter=5000)
CB_PARAMS = dict(iterations=2000, learning_rate=0.05, depth=6, loss_function="Logloss",
                 eval_metric="Logloss", od_type="Iter", od_wait=100, use_best_model=True,
                 thread_count=4, verbose=0, allow_writing_files=False)


def fit_woe_logit(Xdf: pd.DataFrame, y: np.ndarray, train: np.ndarray, seed: int):
    """학습셋 행만으로 WoE와 로지스틱을 학습한다(학습셋 밖 라벨은 보지 않음)."""
    woe = WoETransformer().fit(Xdf.iloc[train], y[train])
    lr = LogisticRegression(random_state=seed, **LR_PARAMS).fit(woe.transform(Xdf.iloc[train]).to_numpy(), y[train])
    return woe, lr


def fit_models(Xdf: pd.DataFrame, y: np.ndarray, parts: dict, seed: int) -> dict:
    X = Xdf.to_numpy(dtype=float)
    tr, es = parts["train"], parts["es"]
    a = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **LR_PARAMS)).fit(X[tr], y[tr])
    woe, b = fit_woe_logit(Xdf, y, tr, seed)
    c = CatBoostClassifier(random_seed=seed, **CB_PARAMS).fit(X[tr], y[tr], eval_set=(X[es], y[es]))
    return {"A_logit_raw": a, "B_logit_woe": (woe, b), "C_catboost": c}


def predict(models: dict, name: str, Xdf: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    m = models[name]
    if name == "B_logit_woe":
        woe, lr = m
        return lr.predict_proba(woe.transform(Xdf.iloc[idx]).to_numpy())[:, 1]
    return m.predict_proba(Xdf.iloc[idx].to_numpy(dtype=float))[:, 1]


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Platt:
    """보정 · 정책셋에서 logit(PD) → 로지스틱(규제 없음)."""

    def fit(self, p, y):
        self.lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=5000).fit(_logit(p).reshape(-1, 1), y)
        return self

    def transform(self, p):
        return self.lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]

    @property
    def params(self):
        return {"slope": float(self.lr.coef_[0, 0]), "intercept": float(self.lr.intercept_[0])}
