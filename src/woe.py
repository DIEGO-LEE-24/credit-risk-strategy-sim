"""WoE(Weight of Evidence) 변환 — 스코어카드식 기준 모델용.

규칙은 README "사전에 정한 설계 · WoE 변환 규칙"과 같다. fit()에 들어온 데이터(= 해당 seed의 학습셋)만으로
구간 경계 · 병합 · WoE 값을 정한다. transform()은 라벨을 받지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
ZERO_SPECIAL = set(BILL_COLS + PAYAMT_COLS)   # 금액 0 = 별도 구간
NEG_SPECIAL = set(BILL_COLS)                  # 음수 청구액 = 별도 구간

RARE_SHARE = 0.05        # 범주: 학습셋 5% 미만이면 OTHER
MIN_BIN_SHARE = 0.05     # 연속형 일반 구간 최소 크기: 학습셋 전체의 5%
INIT_BINS = 6
MAX_BINS = 5
MIN_BINS = 3
MINOR_REVERSAL = 0.02    # 2%p 미만의 역전만 병합
SMOOTH = 0.5


def _woe(good: float, bad: float, G: float, B: float) -> float:
    if good == 0 or bad == 0:
        good, bad = good + SMOOTH, bad + SMOOTH
    return float(np.log((good / G) / (bad / B)))


class _Bins:
    """연속형 일반 구간: interior edges + 구간별 (n, bad). 구간 i = (edges[i-1], edges[i]]."""

    def __init__(self, edges, n, bad):
        self.edges = list(edges)
        self.n = list(n)
        self.bad = list(bad)

    def rate(self, i):
        return self.bad[i] / self.n[i] if self.n[i] else 0.0

    def merge(self, j):
        """구간 j와 j+1을 합친다(경계 j 제거)."""
        self.n[j] += self.n.pop(j + 1)
        self.bad[j] += self.bad.pop(j + 1)
        self.edges.pop(j)

    def __len__(self):
        return len(self.n)


def _assign(edges, v):
    return np.searchsorted(np.asarray(edges, dtype=float), v, side="left")


class WoETransformer:
    def __init__(self):
        self.specs_: dict = {}
        self.columns_: list[str] = []

    # ------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y) -> "WoETransformer":
        y = np.asarray(y).astype(int)
        self.columns_ = list(X.columns)
        self.n_train_ = len(y)
        G, B = float((y == 0).sum()), float((y == 1).sum())
        for c in self.columns_:
            x = X[c].to_numpy()
            if c in CATEGORICAL:
                self.specs_[c] = self._fit_cat(x, y, G, B)
            else:
                self.specs_[c] = self._fit_num(c, x.astype(float), y, G, B)
        return self

    def _fit_cat(self, x, y, G, B):
        n = len(x)
        codes, counts = np.unique(x, return_counts=True)
        mapping = {}
        for code, cnt in zip(codes, counts):
            mapping[int(code)] = str(int(code)) if cnt / n >= RARE_SHARE else "OTHER"
        labels = np.array([mapping[int(v)] for v in x])
        rows = []
        woe = {}
        for lab in sorted(set(mapping.values()), key=lambda s: (s == "OTHER", s)):
            m = labels == lab
            nb, ng = int(y[m].sum()), int((1 - y[m]).sum())
            woe[lab] = _woe(ng, nb, G, B)
            members = sorted(k for k, v in mapping.items() if v == lab)
            rows.append({"bin": lab, "members": " ".join(map(str, members)), "n": int(m.sum()),
                         "n_bad": nb, "woe": woe[lab], "goodpct": ng / G, "badpct": nb / B})
        return {"type": "cat", "map": mapping, "woe": woe, "rows": rows}

    def _special_masks(self, c, x):
        masks = {}
        if c in NEG_SPECIAL:
            masks["NEG"] = x < 0
        if c in ZERO_SPECIAL:
            masks["ZERO"] = x == 0
        return masks

    def _fit_num(self, c, x, y, G, B):
        masks = self._special_masks(c, x)
        regular = np.ones(len(x), dtype=bool)
        for m in masks.values():
            regular &= ~m
        xr, yr = x[regular], y[regular]
        q = np.quantile(xr, np.arange(1, INIT_BINS) / INIT_BINS)
        edges = np.unique(q)
        # 마지막 경계가 최댓값과 같으면 빈 구간이 생기므로 제거
        edges = edges[edges < xr.max()]
        idx = _assign(edges, xr)
        k = len(edges) + 1
        bins = _Bins(edges, [int((idx == i).sum()) for i in range(k)],
                     [int(yr[idx == i].sum()) for i in range(k)])
        # 빈 구간 제거(이웃과 병합)
        i = 0
        while i < len(bins):
            if bins.n[i] == 0 and len(bins) > 1:
                bins.merge(i if i < len(bins) - 1 else i - 1)
                continue
            i += 1
        min_n = MIN_BIN_SHARE * len(x)
        # 병합 1: 작은 구간 → 불이행률이 더 가까운 이웃
        while len(bins) > 1:
            small = [i for i in range(len(bins)) if bins.n[i] < min_n]
            if not small:
                break
            i = min(small, key=lambda j: (bins.n[j], j))
            if i == 0:
                j = 0
            elif i == len(bins) - 1:
                j = i - 1
            else:
                left = abs(bins.rate(i) - bins.rate(i - 1))
                right = abs(bins.rate(i) - bins.rate(i + 1))
                j = i - 1 if left <= right else i
            bins.merge(j)
        # 병합 2: 최대 MAX_BINS개
        while len(bins) > MAX_BINS:
            diffs = [abs(bins.rate(j + 1) - bins.rate(j)) for j in range(len(bins) - 1)]
            bins.merge(int(np.argmin(diffs)))
        # 병합 3: 작은 역전만(구간이 MIN_BINS보다 많을 때)
        while len(bins) > MIN_BINS:
            direction = np.sign(bins.rate(len(bins) - 1) - bins.rate(0))
            if direction == 0:
                break
            cand = []
            for j in range(len(bins) - 1):
                d = bins.rate(j + 1) - bins.rate(j)
                if np.sign(d) == -direction and abs(d) < MINOR_REVERSAL:
                    cand.append((abs(d), j))
            if not cand:
                break
            bins.merge(min(cand)[1])
        woe_reg = []
        rows = []
        bounds = [-np.inf] + list(bins.edges) + [np.inf]
        for i in range(len(bins)):
            nb, n = bins.bad[i], bins.n[i]
            w = _woe(n - nb, nb, G, B)
            woe_reg.append(w)
            rows.append({"bin": f"({bounds[i]:g}, {bounds[i + 1]:g}]", "members": "", "n": n, "n_bad": nb,
                         "woe": w, "goodpct": (n - nb) / G, "badpct": nb / B})
        woe_sp = {}
        for name, m in masks.items():
            n, nb = int(m.sum()), int(y[m].sum())
            if n == 0:
                continue   # 학습셋에 없던 특수값 → transform 때 중립 0
            woe_sp[name] = _woe(n - nb, nb, G, B)
            rows.append({"bin": name, "members": "", "n": n, "n_bad": nb, "woe": woe_sp[name],
                         "goodpct": (n - nb) / G, "badpct": nb / B})
        return {"type": "num", "edges": list(bins.edges), "woe_regular": woe_reg,
                "woe_special": woe_sp, "rows": rows}

    # ------------------------------------------------------------ transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.columns_:
            s = self.specs_[c]
            x = X[c].to_numpy()
            if s["type"] == "cat":
                out[c] = np.array([s["woe"].get(s["map"].get(int(v), None), 0.0) for v in x], dtype=float)
            else:
                xf = x.astype(float)
                w = np.asarray(s["woe_regular"], dtype=float)[_assign(s["edges"], xf)]
                for name, m in self._special_masks(c, xf).items():
                    w = np.where(m, s["woe_special"].get(name, 0.0), w)
                out[c] = w
        return pd.DataFrame(out, index=X.index)

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    # ------------------------------------------------------------ 기록
    def table(self) -> pd.DataFrame:
        rows = []
        for c in self.columns_:
            s = self.specs_[c]
            iv = sum((r["goodpct"] - r["badpct"]) * r["woe"] for r in s["rows"])
            for r in s["rows"]:
                rows.append({"variable": c, "type": s["type"], **r,
                             "bad_rate": r["n_bad"] / r["n"] if r["n"] else float("nan"), "iv_variable": iv})
        return pd.DataFrame(rows)
