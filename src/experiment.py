"""본 실험: 묶음 분할 · 모델 세 개 · 지표 · 승인 전략 A/B · 수익.

사용:
  .venv\\Scripts\\python.exe -I src\\experiment.py --seeds 42 --out results\\m2p_seed42      (M2')
  .venv\\Scripts\\python.exe -I src\\experiment.py --seeds 42-63 --out results\\seeds22     (M3 · M4)
결과(out 폴더 · 모두 seed 열 포함 긴 표):
  split_sizes.csv · metrics.csv · strategyA_policy.csv · strategyA_rank.csv · strategyA_opt.csv
  strategyB.csv · baselines.csv · platt_params.csv · catboost_iterations.csv
  calibration_seed42.csv · woe_table_seed42.csv (seed 42가 포함될 때) · run.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from common import (ROOT, TARGET, SEEDS, APPROVAL_RATES, LOSSES, RATE_GRID, load_data, feature_columns,
                    group_ids, make_or_load_test_split, seed_split, group_crossings, basic_metrics,
                    calibration_table, approve_exact_rate, quantile_threshold, summarize_approval,
                    profit_per_customer, breakeven_pd, run_metadata, write_json)
from models import MODELS, CB_PARAMS, LR_PARAMS, fit_models, predict, Platt


def parse_seeds(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in s.split(",")]


def run_seed(seed: int, df: pd.DataFrame, Xdf: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
             rest_idx: np.ndarray, test_idx: np.ndarray) -> dict:
    parts = seed_split(y, groups, rest_idx, seed)
    all_parts = {**parts, "test": test_idx}
    out = {k: [] for k in ["split_sizes", "metrics", "strategyA_policy", "strategyA_rank", "strategyA_opt",
                           "strategyB", "platt_params", "catboost_iterations", "calibration"]}
    crossing = group_crossings(groups, all_parts)
    for name, idx in all_parts.items():
        out["split_sizes"].append({"seed": seed, "split": name, "n": int(len(idx)),
                                   "n_groups": int(len(np.unique(groups[idx]))),
                                   "default_rate": float(y[idx].mean()), "group_crossings_all_splits": crossing})

    models = fit_models(Xdf, y, parts, seed)
    out["catboost_iterations"].append({"seed": seed, "best_iteration": int(models["C_catboost"].get_best_iteration())})
    y_cal, y_te = y[parts["cal"]], y[test_idx]

    for name in MODELS:
        p = {s: predict(models, name, Xdf, idx) for s, idx in all_parts.items()}
        platt = Platt().fit(p["cal"], y_cal)
        out["platt_params"].append({"seed": seed, "model": name, **platt.params})
        p_te_cal = platt.transform(p["test"])

        # ---- 지표
        for s in ["train", "es", "cal", "test"]:
            row = {"seed": seed, "model": name, "split": s, "n": int(len(p[s])),
                   "mean_pred": float(p[s].mean()), "actual_rate": float(y[all_parts[s]].mean()),
                   **basic_metrics(y[all_parts[s]], p[s])}
            if s == "test":
                bm = basic_metrics(y_te, p_te_cal)
                row.update({"mean_pred_platt": float(p_te_cal.mean()), "brier_platt": bm["brier"],
                            "auroc_platt": bm["auroc"], "ks_platt": bm["ks"]})
            out["metrics"].append(row)
        if seed == 42:
            for kind, pp in [("raw", p["test"]), ("platt", p_te_cal)]:
                ct = calibration_table(y_te, pp)
                ct.insert(0, "pd_kind", kind)
                ct.insert(0, "model", name)
                out["calibration"].append(ct)

        # ---- 전략 A ①: 보정 · 정책셋 분위수 기준을 시험셋에 적용
        for r in APPROVAL_RATES:
            t = quantile_threshold(p["cal"], r)
            out["strategyA_policy"].append({"seed": seed, "model": name, "target_rate": r, "threshold_pd": t,
                                            **summarize_approval(y_te, p["test"] <= t)})
        # ---- 전략 A ②: 시험셋 정확 절단(순위 비교)
        for r in APPROVAL_RATES:
            out["strategyA_rank"].append({"seed": seed, "model": name, "target_rate": r,
                                          **summarize_approval(y_te, approve_exact_rate(p["test"], r))})
        # ---- 최적 승인율: 보정 · 정책셋에서 고르고 시험셋은 평가만
        for L in LOSSES:
            cal_prof = np.array([profit_per_customer(y_cal, approve_exact_rate(p["cal"], r), L) for r in RATE_GRID])
            i_best = int(np.argmax(cal_prof))          # 동률이면 낮은 승인율(격자 앞쪽)
            r_star = float(RATE_GRID[i_best])
            t = quantile_threshold(p["cal"], r_star)
            ev = summarize_approval(y_te, p["test"] <= t, Ls=[L])
            te_prof = np.array([profit_per_customer(y_te, approve_exact_rate(p["test"], r), L) for r in RATE_GRID])
            j_best = int(np.argmax(te_prof))
            out["strategyA_opt"].append({"seed": seed, "model": name, "L": L, "r_star_cal": r_star,
                                         "cal_profit_at_r_star": float(cal_prof[i_best]), "threshold_pd": t,
                                         "test_n_approved": ev["n_approved"], "test_approval_rate": ev["approval_rate"],
                                         "test_approved_default_rate": ev["approved_default_rate"],
                                         "test_profit": ev[f"profit_L{L}"],
                                         "posthoc_test_best_rate": float(RATE_GRID[j_best]),
                                         "posthoc_test_best_profit": float(te_prof[j_best])})
        # ---- 전략 B: 손익분기 PD
        for kind, pp in [("raw", p["test"]), ("platt", p_te_cal)]:
            for L in LOSSES:
                ev = summarize_approval(y_te, pp < breakeven_pd(L), Ls=[L])
                out["strategyB"].append({"seed": seed, "model": name, "pd_kind": kind, "L": L,
                                         "breakeven_pd": breakeven_pd(L), "n_approved": ev["n_approved"],
                                         "approval_rate": ev["approval_rate"],
                                         "approved_default_rate": ev["approved_default_rate"],
                                         "profit": ev[f"profit_L{L}"]})
    res = {k: (pd.concat(v, ignore_index=True) if k == "calibration" and v else pd.DataFrame(v))
           for k, v in out.items()}
    if seed == 42:
        res["woe_table"] = models["B_logit_woe"][0].table()
        coef = models["B_logit_woe"][1]
        res["woe_coef"] = pd.DataFrame({"variable": list(Xdf.columns) + ["(intercept)"],
                                        "coef": list(coef.coef_[0]) + [float(coef.intercept_[0])]})
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    df = load_data()
    feats = feature_columns(df)
    Xdf = df[feats]
    y = df[TARGET].to_numpy()
    groups = group_ids(df)
    rest_idx, test_idx = make_or_load_test_split(df, groups)

    collected: dict[str, list] = {}
    for seed in seeds:
        res = run_seed(seed, df, Xdf, y, groups, rest_idx, test_idx)
        for k, v in res.items():
            collected.setdefault(k, []).append(v)
        print(f"seed {seed} done", flush=True)

    names = {"calibration": "calibration_seed42", "woe_table": "woe_table_seed42", "woe_coef": "woe_coef_seed42"}
    for k, frames in collected.items():
        frames = [f for f in frames if len(f)]
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(out / f"{names.get(k, k)}.csv", index=False)
    base = []
    for L in LOSSES:
        for policy, mask in [("approve_all", np.ones(len(test_idx), bool)), ("reject_all", np.zeros(len(test_idx), bool))]:
            s = summarize_approval(y[test_idx], mask, Ls=[L])
            s["profit"] = s.pop(f"profit_L{L}")
            base.append({"policy": policy, "L": L, **s})
    pd.DataFrame(base).to_csv(out / "baselines.csv", index=False)
    write_json(out / "run.json", run_metadata({"seeds": seeds, "n_test": int(len(test_idx)),
                                               "logistic_params": LR_PARAMS, "catboost_params": CB_PARAMS}))

    m = pd.concat(collected["metrics"])
    print(m[m.split == "test"].groupby("model")[["auroc", "ks", "brier", "brier_platt"]].mean().round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
