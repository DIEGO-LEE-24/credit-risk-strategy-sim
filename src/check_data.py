"""M1 · 분할 점검: 행/열 · 불이행 비율 · 결측 · 중복(묶음) · 누수 점검 · 묶음 분할 교차 검사.

사용: .venv\\Scripts\\python.exe -I src\\check_data.py
결과: results/data_check.json · results/split_check.csv · results/test_indices.csv(없으면 생성)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import (RESULTS, TARGET, ID_COL, SEEDS, load_data, feature_columns, group_ids,
                    make_or_load_test_split, seed_split, group_crossings, run_metadata, write_json)


def main() -> int:
    df = load_data()
    feats = feature_columns(df)
    y = df[TARGET].to_numpy()
    groups = group_ids(df)
    sizes = np.bincount(groups)

    single_auc = {c: float(max(roc_auc_score(y, df[c]), 1 - roc_auc_score(y, df[c]))) for c in feats}
    top_single = sorted(single_auc.items(), key=lambda kv: -kv[1])[:5]
    amt_cols = [c for c in feats if c.startswith("BILL_AMT") or c.startswith("PAY_AMT")]
    multi = sizes[groups] > 1
    conflict_groups = pd.Series(y).groupby(groups).nunique()
    conflict_rows = int(np.isin(groups, conflict_groups[conflict_groups > 1].index).sum())

    rest_idx, test_idx = make_or_load_test_split(df, groups)
    rows = []
    for seed in SEEDS:
        parts = {**seed_split(y, groups, rest_idx, seed), "test": test_idx}
        cross = group_crossings(groups, parts)
        idx_overlap = sum(len(np.intersect1d(parts[a], parts[b]))
                          for i, a in enumerate(parts) for b in list(parts)[i + 1:])
        for name, idx in parts.items():
            rows.append({"seed": seed, "split": name, "n": int(len(idx)), "n_groups": int(len(np.unique(groups[idx]))),
                         "default_rate": float(y[idx].mean()), "group_crossings": cross, "row_overlap": idx_overlap})
    sc = pd.DataFrame(rows)
    sc.to_csv(RESULTS / "split_check.csv", index=False)

    out = {
        "meta": run_metadata(),
        "n_rows": int(len(df)), "n_cols_total": int(df.shape[1]), "n_features": len(feats),
        "default_rate": float(y.mean()), "n_default": int(y.sum()),
        "missing_cells": int(df.isna().sum().sum()), "id_unique": bool(df[ID_COL].is_unique),
        "groups": {
            "n_groups": int(len(sizes)),
            "n_groups_size_gt1": int((sizes > 1).sum()),
            "rows_in_groups_size_gt1": int(multi.sum()),
            "largest_group_size": int(sizes.max()),
            "rows_in_multi_groups_with_all_amounts_zero": int((multi & (df[amt_cols].abs().sum(axis=1) == 0).to_numpy()).sum()),
            "rows_in_groups_with_conflicting_target": conflict_rows,
        },
        "leakage": {
            "target_in_features": TARGET in feats, "id_in_features": ID_COL in feats,
            "top5_single_feature_auroc": top_single,
            "features_with_single_auroc_ge_0.95": [c for c, a in single_auc.items() if a >= 0.95],
            "id_vs_target_auroc": float(roc_auc_score(y, df[ID_COL])),
            "time_note": "변수 = 2005년 4~9월 상환상태 · 청구액 · 납부액, 타깃 = 2005년 10월 불이행(UCI 설명 기준)",
        },
        "split_summary": {
            "max_group_crossings_over_seeds": int(sc["group_crossings"].max()),
            "max_row_overlap_over_seeds": int(sc["row_overlap"].max()),
            "n_test": int(len(test_idx)), "test_default_rate": float(y[test_idx].mean()),
            "size_range_by_split": sc.groupby("split")["n"].agg(["min", "max"]).to_dict("index"),
            "default_rate_range_by_split": sc.groupby("split")["default_rate"].agg(["min", "max"]).round(4).to_dict("index"),
        },
    }
    write_json(RESULTS / "data_check.json", out)
    print("rows", out["n_rows"], "default_rate", round(out["default_rate"], 4), "groups", out["groups"])
    print("split", out["split_summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
