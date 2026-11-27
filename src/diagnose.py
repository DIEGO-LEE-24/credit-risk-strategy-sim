"""사후 분석(사전 설계 밖 · 결과를 본 뒤 추가): 승인율 90%에서 순위가 뒤집힌 이유를 보기 위한 진단과
성별 · 연령대별 승인율 · 불이행률 표(심층 분석 없음).

같은 seed · 같은 코드로 모델을 다시 학습하므로 예측값은 experiment.py와 같다.
사용: .venv\\Scripts\\python.exe -I src\\diagnose.py [--seeds 42-63] [--out results\\posthoc]
결과:
  tail_diagnostics.csv   seed × 모델: KS 최대점의 승인율 · 거절 10/20/40%에서 불이행 포착률 · 그 절단점의 TPR−FPR
  tail_summary.csv       위 표의 모델별 평균
  group_rates.csv        승인율 70% 정확 절단 기준 성별 · 연령대별 승인율과 승인 고객 불이행률(seed 평균)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from common import (ROOT, TARGET, load_data, feature_columns, group_ids, make_or_load_test_split, seed_split,
                    approve_exact_rate, run_metadata, write_json)
from experiment import parse_seeds
from models import MODELS, fit_models, predict

REJECT_SHARES = [0.10, 0.20, 0.40]


def ks_location(y, p) -> tuple[float, float]:
    """KS 최대점과 그 점의 승인율(= 예측 PD가 기준 미만인 비율)."""
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.argmax(np.abs(tpr - fpr)))
    reject_share = float((p >= thr[i]).mean())
    return float(abs(tpr[i] - fpr[i])), 1.0 - reject_share


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42-63")
    ap.add_argument("--out", default="results/posthoc")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    df = load_data()
    Xdf = df[feature_columns(df)]
    y = df[TARGET].to_numpy()
    groups = group_ids(df)
    rest_idx, test_idx = make_or_load_test_split(df, groups)
    y_te = y[test_idx]
    sex = df["SEX"].to_numpy()[test_idx]
    age = df["AGE"].to_numpy()[test_idx]
    age_band = np.select([age < 30, age < 40, age < 50], ["20s", "30s", "40s"], "50+")

    tail, grp = [], []
    for seed in parse_seeds(args.seeds):
        parts = seed_split(y, groups, rest_idx, seed)
        models = fit_models(Xdf, y, parts, seed)
        for name in MODELS:
            p = predict(models, name, Xdf, test_idx)
            ks, appr_at_ks = ks_location(y_te, p)
            row = {"seed": seed, "model": name, "ks": ks, "approval_rate_at_ks_max": appr_at_ks}
            for s in REJECT_SHARES:
                rejected = ~approve_exact_rate(p, 1 - s)
                tpr = y_te[rejected].sum() / y_te.sum()
                fpr = (1 - y_te[rejected]).sum() / (1 - y_te).sum()
                row[f"bad_capture_reject{int(s*100)}"] = float(tpr)
                row[f"good_reject_share_reject{int(s*100)}"] = float(fpr)
                row[f"tpr_minus_fpr_reject{int(s*100)}"] = float(tpr - fpr)
                row[f"default_rate_in_rejected{int(s*100)}"] = float(y_te[rejected].mean())
            tail.append(row)
            appr = approve_exact_rate(p, 0.70)
            for gname, gval in [("SEX", sex), ("AGE_BAND", age_band)]:
                for v in np.unique(gval):
                    m = gval == v
                    grp.append({"seed": seed, "model": name, "group_var": gname, "group": str(v),
                                "n": int(m.sum()), "actual_default_rate": float(y_te[m].mean()),
                                "approval_rate": float(appr[m].mean()),
                                "approved_default_rate": float(y_te[m & appr].mean())})
        print(f"seed {seed} done", flush=True)

    tail = pd.DataFrame(tail)
    tail.to_csv(out / "tail_diagnostics.csv", index=False)
    tail.drop(columns="seed").groupby("model").mean().reset_index().to_csv(out / "tail_summary.csv", index=False)
    grp = pd.DataFrame(grp)
    grp.groupby(["model", "group_var", "group"]).agg(n=("n", "first"), actual_default_rate=("actual_default_rate", "first"),
                                                     approval_rate=("approval_rate", "mean"),
                                                     approved_default_rate=("approved_default_rate", "mean")
                                                     ).reset_index().to_csv(out / "group_rates.csv", index=False)
    write_json(out / "run.json", run_metadata({"seeds": args.seeds, "note": "사후 분석 · 사전 설계 밖"}))
    print(tail.drop(columns="seed").groupby("model").mean().round(4).T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
