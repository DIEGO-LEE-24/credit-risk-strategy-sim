"""핵심 시험: KS · 승인 함수 · 수익 · 묶음 분할 · WoE 학습셋 한정 · 미등록 범주 · 같은 seed 재실행."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from common import (RAW_XLS, TARGET, SEEDS, ks_statistic, approve_exact_rate, rank_order,  # noqa: E402
                    profit_per_customer, breakeven_pd, quantile_threshold, load_data, feature_columns,
                    group_ids, make_or_load_test_split, seed_split, group_crossings)
from woe import WoETransformer  # noqa: E402
from models import fit_woe_logit  # noqa: E402

needs_data = pytest.mark.skipif(not RAW_XLS.exists(), reason="data/raw 없음 — src/download_data.py 먼저")


# ---------------------------------------------------------------- 지표 · 승인 · 수익
def test_ks_matches_scipy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    s = rng.normal(size=2000) + 0.8 * y
    expected = ks_2samp(s[y == 1], s[y == 0]).statistic
    assert ks_statistic(y, s) == pytest.approx(expected, abs=1e-12)


def test_approve_exact_rate_count_and_ties():
    p = np.array([0.3, 0.1, 0.1, 0.5, 0.1, 0.2])
    # 동률(0.1 세 개)은 행 번호 순: 1, 2, 4
    assert list(rank_order(p)) == [1, 2, 4, 5, 0, 3]
    m = approve_exact_rate(p, 0.5)
    assert m.sum() == 3 and list(np.flatnonzero(m)) == [1, 2, 4]
    assert approve_exact_rate(p, 0.0).sum() == 0
    assert approve_exact_rate(p, 1.0).sum() == 6


def test_approval_does_not_use_labels():
    p = np.linspace(0, 1, 101)
    m1 = approve_exact_rate(p, 0.7)
    m2 = approve_exact_rate(p.copy(), 0.7)
    assert np.array_equal(m1, m2)


def test_profit_and_breakeven():
    y = np.array([0, 0, 1, 1, 0])
    approved = np.array([1, 1, 1, 0, 0], bool)
    assert profit_per_customer(y, approved, 5) == pytest.approx((2 - 5 * 1) / 5)
    assert profit_per_customer(y, np.zeros(5, bool), 5) == 0
    assert breakeven_pd(5) == pytest.approx(1 / 6)
    assert quantile_threshold([0.1, 0.2], 0) == -np.inf and quantile_threshold([0.1, 0.2], 1) == np.inf


# ---------------------------------------------------------------- WoE
def test_woe_unseen_category_is_neutral():
    X = pd.DataFrame({"EDUCATION": [1] * 50 + [2] * 50, "AGE": np.arange(100) + 20})
    y = np.array([0, 1] * 25 + [0, 0, 0, 1] * 12 + [0, 0])
    w = WoETransformer().fit(X, y)
    out = w.transform(pd.DataFrame({"EDUCATION": [1, 2, 9], "AGE": [30, 40, 50]}))
    assert out["EDUCATION"].iloc[2] == 0.0          # 학습셋에 없던 코드 9 → 중립
    assert out["EDUCATION"].iloc[0] != 0.0


def test_woe_special_bins_and_unseen_special():
    rng = np.random.default_rng(1)
    bill = np.concatenate([np.zeros(200), rng.uniform(1, 1000, 800)])
    y = rng.integers(0, 2, 1000)
    w = WoETransformer().fit(pd.DataFrame({"BILL_AMT1": bill}), y)
    spec = w.specs_["BILL_AMT1"]
    assert "ZERO" in spec["woe_special"] and "NEG" not in spec["woe_special"]
    out = w.transform(pd.DataFrame({"BILL_AMT1": [-50.0, 0.0]}))
    assert out["BILL_AMT1"].iloc[0] == 0.0          # 학습셋에 없던 음수 청구액 → 중립
    assert out["BILL_AMT1"].iloc[1] == pytest.approx(spec["woe_special"]["ZERO"])
    regular = [r for r in spec["rows"] if r["bin"] not in ("ZERO", "NEG")]
    assert 1 <= len(regular) <= 5
    assert all(r["n"] >= 0.05 * 1000 for r in regular)


@needs_data
def test_woe_uses_training_labels_only():
    """학습셋 밖(조기 종료 · 보정 · 시험) 라벨을 뒤집어도 WoE 표와 계수가 그대로여야 한다."""
    df = load_data()
    Xdf = df[feature_columns(df)]
    y = df[TARGET].to_numpy()
    groups = group_ids(df)
    rest_idx, test_idx = make_or_load_test_split(df, groups)
    parts = seed_split(y, groups, rest_idx, 42)
    y2 = y.copy()
    outside = np.setdiff1d(np.arange(len(y)), parts["train"])
    y2[outside] = 1 - y2[outside]
    w1, lr1 = fit_woe_logit(Xdf, y, parts["train"], 42)
    w2, lr2 = fit_woe_logit(Xdf, y2, parts["train"], 42)
    pd.testing.assert_frame_equal(w1.table(), w2.table())
    assert np.array_equal(lr1.coef_, lr2.coef_)
    pd.testing.assert_frame_equal(w1.transform(Xdf.iloc[test_idx]), w2.transform(Xdf.iloc[test_idx]))


# ---------------------------------------------------------------- 분할
@needs_data
def test_group_split_no_crossing_all_seeds():
    df = load_data()
    y = df[TARGET].to_numpy()
    groups = group_ids(df)
    rest_idx, test_idx = make_or_load_test_split(df, groups)
    for seed in SEEDS:
        parts = {**seed_split(y, groups, rest_idx, seed), "test": test_idx}
        assert group_crossings(groups, parts) == 0
        assert sum(len(v) for v in parts.values()) == len(df)


# ---------------------------------------------------------------- 재실행
@needs_data
def test_same_seed_same_result():
    from experiment import run_seed
    df = load_data()
    Xdf = df[feature_columns(df)]
    y = df[TARGET].to_numpy()
    groups = group_ids(df)
    rest_idx, test_idx = make_or_load_test_split(df, groups)
    r1 = run_seed(43, df, Xdf, y, groups, rest_idx, test_idx)
    r2 = run_seed(43, df, Xdf, y, groups, rest_idx, test_idx)
    for k in ["metrics", "strategyA_policy", "strategyB", "strategyA_opt"]:
        pd.testing.assert_frame_equal(r1[k], r2[k], check_exact=True)
