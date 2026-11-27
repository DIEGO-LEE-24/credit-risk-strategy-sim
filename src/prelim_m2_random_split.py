"""예비 실험(무작위 분할 · seed 42) 재현 스크립트 — 본 실험 아님.

입력 23개가 같은 행(108행)이 분할 사이에 걸칠 수 있어 본 실험은 묶음 분할(experiment.py)로 바꿨다.
이 스크립트는 results/prelim_m2/ 의 숫자를 다시 만들기 위해서만 남겨 둔다.

사용: .venv\\Scripts\\python.exe -I src\\prelim_m2_random_split.py [--out results\\prelim_m2]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (RESULTS, TARGET, load_data, feature_columns, prelim_random_split,
                    basic_metrics, calibration_table, write_json, run_metadata)

RATES = [0.60, 0.70, 0.80, 0.90]
LR_PARAMS = dict(C=1.0, solver="lbfgs", max_iter=2000)
CB_PARAMS = dict(iterations=2000, learning_rate=0.05, depth=6, loss_function="Logloss",
                 eval_metric="Logloss", od_type="Iter", od_wait=100, use_best_model=True,
                 thread_count=4, verbose=0, allow_writing_files=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "prelim_m2"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed = 42
    df = load_data()
    feats = feature_columns(df)
    X = df[feats].to_numpy(dtype=float)
    y = df[TARGET].to_numpy()
    tr, va, te = prelim_random_split(df, seed)

    lr = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **LR_PARAMS)).fit(X[tr], y[tr])
    cb = CatBoostClassifier(random_seed=seed, **CB_PARAMS).fit(X[tr], y[tr], eval_set=(X[va], y[va]))
    metric_rows, appr_rows, rank_rows, cals = [], [], [], []
    for name, m in {"logistic": lr, "catboost": cb}.items():
        p_va, p_te = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
        for split, yy, pp in [("val", y[va], p_va), ("test", y[te], p_te)]:
            metric_rows.append({"seed": seed, "model": name, "split": split, "n": len(yy),
                                "mean_pred": float(pp.mean()), "actual_rate": float(yy.mean()),
                                **basic_metrics(yy, pp)})
        for r in RATES:
            t = float(np.quantile(p_va, r))
            a = p_te <= t
            appr_rows.append({"seed": seed, "model": name, "target_approval_rate": r, "threshold_pd": t,
                              "realized_approval_rate": float(a.mean()), "n_approved": int(a.sum()),
                              "approved_default_rate": float(y[te][a].mean())})
            k = int(round(len(p_te) * r))
            sel = np.argsort(p_te, kind="mergesort")[:k]
            rank_rows.append({"seed": seed, "model": name, "approval_rate": r, "n_approved": k,
                              "approved_default_rate": float(y[te][sel].mean())})
        c = calibration_table(y[te], p_te)
        c.insert(0, "model", name)
        cals.append(c)
    pd.DataFrame(metric_rows).to_csv(out / "m2_seed42_metrics.csv", index=False)
    pd.DataFrame(appr_rows).to_csv(out / "m2_seed42_approval.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(out / "m2_seed42_approval_rank.csv", index=False)
    pd.concat(cals).to_csv(out / "m2_seed42_calibration.csv", index=False)
    write_json(out / "m2_seed42_run.json", run_metadata({"note": "예비 실험(무작위 분할)", "seed": seed,
                                                         "catboost_best_iteration": int(cb.get_best_iteration())}))
    print(pd.DataFrame(metric_rows).query("split == 'test'")[["model", "auroc", "ks", "brier"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
