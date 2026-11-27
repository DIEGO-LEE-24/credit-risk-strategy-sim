"""공통 함수: 데이터 읽기, 묶음(그룹) 분할, 지표, 승인 · 수익 계산.

모든 숫자는 이 모듈의 함수로 계산한다(보고서에 손으로 옮긴 값 없음).
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pytest 캡처 등
    pass

ROOT = Path(__file__).resolve().parent.parent
RAW_XLS = ROOT / "data" / "raw" / "default of credit card clients.xls"
RESULTS = ROOT / "results"
TEST_INDEX_FILE = RESULTS / "test_indices.csv"

TARGET = "default payment next month"
ID_COL = "ID"

TEST_N_SPLITS = 5          # 시험셋 = 5등분 중 첫 접힘(약 20%)
TEST_SPLIT_SEED = 0
REST_N_SPLITS = 8          # 나머지 8등분: 0 = 조기 종료, 1 = 보정 · 정책, 2~7 = 학습
SEEDS = list(range(42, 64))

APPROVAL_RATES = [0.60, 0.70, 0.80, 0.90]
LOSSES = [3, 5, 10]
MAIN_LOSS = 5
RATE_GRID = np.round(np.arange(0, 101) / 100, 2)   # 최적 승인율 탐색 격자(0~100%, 1%p)


# ---------------------------------------------------------------- 데이터
def load_data(path: Path = RAW_XLS) -> pd.DataFrame:
    """UCI xls 읽기. 첫 줄은 X1..X23,Y 별칭이라 두 번째 줄을 열 이름으로 쓴다."""
    return pd.read_excel(path, header=1, engine="xlrd")


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (ID_COL, TARGET)]


def group_ids(df: pd.DataFrame) -> np.ndarray:
    """입력 23개 값이 완전히 같은 행 = 같은 묶음."""
    return df.groupby(feature_columns(df), sort=True).ngroup().to_numpy()


# ---------------------------------------------------------------- 분할
def make_or_load_test_split(df: pd.DataFrame, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """시험셋 인덱스를 한 번 만들어 저장하고, 이후에는 파일에서 읽는다."""
    if TEST_INDEX_FILE.exists():
        test_idx = pd.read_csv(TEST_INDEX_FILE)["row_index"].to_numpy()
    else:
        sgkf = StratifiedGroupKFold(n_splits=TEST_N_SPLITS, shuffle=True, random_state=TEST_SPLIT_SEED)
        _, test_idx = next(sgkf.split(np.zeros(len(df)), df[TARGET].to_numpy(), groups))
        test_idx = np.sort(test_idx)
        RESULTS.mkdir(exist_ok=True)
        pd.DataFrame({"row_index": test_idx, "ID": df[ID_COL].to_numpy()[test_idx],
                      "group": groups[test_idx]}).to_csv(TEST_INDEX_FILE, index=False)
    rest_idx = np.setdiff1d(np.arange(len(df)), test_idx)
    return rest_idx, test_idx


def seed_split(y: np.ndarray, groups: np.ndarray, rest_idx: np.ndarray, seed: int) -> dict:
    """나머지를 seed마다 학습 / 조기 종료 / 보정 · 정책으로 나눈다(층화 묶음 분할)."""
    sgkf = StratifiedGroupKFold(n_splits=REST_N_SPLITS, shuffle=True, random_state=seed)
    folds = [te for _, te in sgkf.split(np.zeros(len(rest_idx)), y[rest_idx], groups[rest_idx])]
    es = np.sort(rest_idx[folds[0]])
    cal = np.sort(rest_idx[folds[1]])
    train = np.sort(rest_idx[np.concatenate(folds[2:])])
    return {"train": train, "es": es, "cal": cal}


def group_crossings(groups: np.ndarray, parts: dict) -> int:
    """두 분할 이상에 걸친 묶음 수(0이어야 함)."""
    seen = {}
    crossing = set()
    for name, idx in parts.items():
        for g in np.unique(groups[idx]):
            if g in seen and seen[g] != name:
                crossing.add(g)
            seen[g] = name
    return len(crossing)


# ---------------------------------------------------------------- 지표
def ks_statistic(y_true, score) -> float:
    """KS = max |TPR - FPR| (불이행/정상 점수 분포의 최대 거리)."""
    fpr, tpr, _ = roc_curve(y_true, score)
    return float(np.max(np.abs(tpr - fpr)))


def basic_metrics(y_true, p) -> dict:
    return {
        "auroc": float(roc_auc_score(y_true, p)),
        "ks": ks_statistic(y_true, p),
        "brier": float(brier_score_loss(y_true, p)),
    }


def calibration_table(y_true, p, n_bins: int = 10) -> pd.DataFrame:
    """예측 PD 10분위 구간별 평균 예측 대 실제 불이행률(동률은 행 순서)."""
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False) + 1
    return d.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), actual_rate=("y", "mean"),
                                min_pred=("p", "min"), max_pred=("p", "max")).reset_index()


# ---------------------------------------------------------------- 승인 · 수익
def profit_per_customer(y_true, approved, L: float) -> float:
    """(승인 · 정상 − L × 승인 · 불이행) / 평가 고객 수. 거절은 0."""
    y_true = np.asarray(y_true)
    approved = np.asarray(approved, dtype=bool)
    good = int(((y_true == 0) & approved).sum())
    bad = int(((y_true == 1) & approved).sum())
    return (good - L * bad) / len(y_true)


def rank_order(p) -> np.ndarray:
    """위험 낮은 순서. 동률은 예측 PD → 행 번호(라벨 미사용)."""
    p = np.asarray(p)
    return np.lexsort((np.arange(len(p)), p))


def approve_exact_rate(p, rate: float) -> np.ndarray:
    """정확히 round(n × rate)명을 위험 낮은 순으로 승인."""
    n = len(p)
    k = int(round(n * rate))
    mask = np.zeros(n, dtype=bool)
    mask[rank_order(p)[:k]] = True
    return mask


def quantile_threshold(p_ref, rate: float) -> float:
    """기준 집합(보정 · 정책셋) 예측 PD의 rate 분위수. PD ≤ 기준이면 승인."""
    if rate <= 0:
        return -np.inf
    if rate >= 1:
        return np.inf
    return float(np.quantile(np.asarray(p_ref), rate))


def summarize_approval(y_true, approved, Ls=LOSSES) -> dict:
    y_true = np.asarray(y_true)
    approved = np.asarray(approved, dtype=bool)
    out = {
        "n_eval": int(len(y_true)),
        "n_approved": int(approved.sum()),
        "approval_rate": float(approved.mean()),
        "approved_default_rate": float(y_true[approved].mean()) if approved.any() else float("nan"),
    }
    for L in Ls:
        out[f"profit_L{L}"] = profit_per_customer(y_true, approved, L)
    return out


def breakeven_pd(L: float) -> float:
    return 1.0 / (1.0 + L)


# ---------------------------------------------------------------- 기록
def run_metadata(extra: dict | None = None) -> dict:
    meta = {
        "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name] + sys.argv),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {p: version(p) for p in
                     ["numpy", "pandas", "scikit-learn", "scipy", "xlrd", "catboost"]},
        "test_split": f"StratifiedGroupKFold(n_splits={TEST_N_SPLITS}, shuffle=True, random_state={TEST_SPLIT_SEED}) fold 0",
        "rest_split": f"StratifiedGroupKFold(n_splits={REST_N_SPLITS}, shuffle=True, random_state=seed): fold0=es, fold1=cal, rest=train",
    }
    if extra:
        meta.update(extra)
    return meta


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# ---------------------------------------------------------------- 예비 실험(무작위 분할) 재현용
PRELIM_TEST_INDEX_FILE = RESULTS / "prelim_m2" / "test_indices.csv"


def prelim_random_split(df: pd.DataFrame, seed: int = 42):
    """예비 실험(results/prelim_m2)의 무작위 분할: 시험 20%(seed 0) · 나머지 75/25."""
    test_idx = pd.read_csv(PRELIM_TEST_INDEX_FILE)["row_index"].to_numpy()
    rest_idx = np.setdiff1d(np.arange(len(df)), test_idx)
    tr, va = train_test_split(rest_idx, test_size=0.25, random_state=seed,
                              stratify=df[TARGET].to_numpy()[rest_idx])
    return np.sort(tr), np.sort(va), test_idx
