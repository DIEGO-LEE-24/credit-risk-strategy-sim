"""M3 · M4 요약: seed 22개 결과(results/seeds22)를 모아 평균 · 표준편차 · 짝 차이 부트스트랩 95% 구간 ·
전략별 수익 · "KS/AUROC 순위 = 수익 순위?" 일치 횟수를 만든다.

사용: .venv\\Scripts\\python.exe -I src\\summarize.py [--src results\\seeds22] [--out results\\summary]
결과: out 폴더의 m3_*.csv · m4_*.csv · summary_tables.md(README에 옮길 표, CSV에서 자동 생성)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from common import ROOT, LOSSES, MAIN_LOSS, run_metadata, write_json
from models import MODELS

BOOT_REPS = 10_000
BOOT_SEED = 20261127
PAIRS = [("B_logit_woe", "A_logit_raw"), ("C_catboost", "B_logit_woe"), ("C_catboost", "A_logit_raw")]
SHORT = {"A_logit_raw": "A", "B_logit_woe": "B", "C_catboost": "C"}


def boot_ci(d: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(d), size=(BOOT_REPS, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(wide: pd.DataFrame, label: dict) -> list[dict]:
    """wide: index = seed, columns = 모델. 쌍마다 차이 평균 · 95% 구간 · 양/음/동률 seed 수."""
    rows = []
    for a, b in PAIRS:
        d = (wide[a] - wide[b]).to_numpy()
        lo, hi = boot_ci(d)
        rows.append({**label, "pair": f"{SHORT[a]}-{SHORT[b]}", "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
                     "ci95_low": lo, "ci95_high": hi, "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum()),
                     "n_tie": int((d == 0).sum()), "n_seeds": int(len(d))})
    return rows


def ranking(values: pd.Series) -> str | None:
    """값이 큰 순서의 모델 순위 문자열. 동률이 있으면 None."""
    if values.duplicated().any():
        return None
    return ">".join(SHORT[m] for m in values.sort_values(ascending=False).index)


def agreement(metric_wide: dict, profit_wide: pd.DataFrame, label: dict) -> dict:
    row = dict(label)
    n = len(profit_wide)
    row["n_seeds"] = n
    for mname, mw in metric_wide.items():
        top_same = full_same = ties = 0
        for s in profit_wide.index:
            pr = ranking(profit_wide.loc[s])
            mr = ranking(mw.loc[s])
            if pr is None or mr is None:
                ties += 1
                continue
            top_same += pr[0] == mr[0]
            full_same += pr == mr
        row[f"top1_same_as_{mname}"] = top_same
        row[f"full_rank_same_as_{mname}"] = full_same
        row[f"ties_{mname}"] = ties
    for a, b in PAIRS:
        dk = np.sign((metric_wide["ks"][a] - metric_wide["ks"][b]).to_numpy())
        dp = np.sign((profit_wide[a] - profit_wide[b]).to_numpy())
        row[f"sign_same_ks_{SHORT[a]}{SHORT[b]}"] = int(((dk == dp) & (dp != 0)).sum())
        row[f"profit_tie_{SHORT[a]}{SHORT[b]}"] = int((dp == 0).sum())
    return row


def md_table(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append(format(v, floatfmt.get(c, ".4f")))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/seeds22")
    ap.add_argument("--out", default="results/summary")
    args = ap.parse_args()
    src, out = ROOT / args.src, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    met = pd.read_csv(src / "metrics.csv")
    te = met[met.split == "test"]
    seeds = sorted(te.seed.unique())

    # ---------------- M3
    m3 = []
    for metric in ["auroc", "ks", "brier", "brier_platt"]:
        g = te.groupby("model")[metric]
        for model in MODELS:
            v = g.get_group(model)
            m3.append({"model": model, "metric": metric, "mean": v.mean(), "sd": v.std(ddof=1),
                       "min": v.min(), "max": v.max(), "n_seeds": len(v)})
    m3 = pd.DataFrame(m3)
    m3.to_csv(out / "m3_metrics_summary.csv", index=False)
    metric_wide = {m: te.pivot(index="seed", columns="model", values=m) for m in ["auroc", "ks", "brier", "brier_platt"]}
    m3d = []
    for m, w in metric_wide.items():
        m3d += paired(w, {"metric": m})
    m3d = pd.DataFrame(m3d)
    m3d.to_csv(out / "m3_paired_diff.csv", index=False)
    # KS 순위 · AUROC 순위 패턴
    pat = []
    for m in ["auroc", "ks"]:
        r = metric_wide[m].apply(ranking, axis=1).fillna("tie").value_counts()
        for k, v in r.items():
            pat.append({"metric": m, "ranking": k, "n_seeds": int(v)})
    pd.DataFrame(pat).to_csv(out / "m3_metric_rank_patterns.csv", index=False)

    # ---------------- M4
    A = pd.read_csv(src / "strategyA_policy.csv")
    R = pd.read_csv(src / "strategyA_rank.csv")
    O = pd.read_csv(src / "strategyA_opt.csv")
    Bs = pd.read_csv(src / "strategyB.csv")
    base = pd.read_csv(src / "baselines.csv")
    base.to_csv(out / "m4_baselines.csv", index=False)

    agg_cols = {"n_approved": "mean", "approval_rate": "mean", "approved_default_rate": "mean"}
    for name, df in [("A_policy", A), ("A_rank", R)]:
        prof = {f"profit_L{L}": ["mean", "std"] for L in LOSSES}
        s = df.groupby(["model", "target_rate"]).agg({**agg_cols, **prof})
        s.columns = ["_".join(c) if c[1] not in ("mean",) or c[0].startswith("profit") else c[0] for c in s.columns]
        s.reset_index().to_csv(out / f"m4_strategy{name}_summary.csv", index=False)
    so = O.groupby(["model", "L"]).agg(r_star_cal_mean=("r_star_cal", "mean"), r_star_cal_min=("r_star_cal", "min"),
                                        r_star_cal_max=("r_star_cal", "max"), test_approval_rate=("test_approval_rate", "mean"),
                                        test_default_rate=("test_approved_default_rate", "mean"),
                                        test_profit_mean=("test_profit", "mean"), test_profit_sd=("test_profit", "std"),
                                        posthoc_best_profit_mean=("posthoc_test_best_profit", "mean")).reset_index()
    so.to_csv(out / "m4_strategyA_opt_summary.csv", index=False)
    sb = Bs.groupby(["model", "pd_kind", "L"]).agg(approval_rate=("approval_rate", "mean"),
                                                   approved_default_rate=("approved_default_rate", "mean"),
                                                   profit_mean=("profit", "mean"), profit_sd=("profit", "std")).reset_index()
    sb.to_csv(out / "m4_strategyB_summary.csv", index=False)

    # 수익 짝 차이와 순위 일치
    settings = []
    for L in LOSSES:
        for r in sorted(A.target_rate.unique()):
            settings.append(({"strategy": "A1_policy", "L": L, "setting": f"rate {r:.2f}"},
                             A[A.target_rate == r].pivot(index="seed", columns="model", values=f"profit_L{L}")))
            settings.append(({"strategy": "A2_rank", "L": L, "setting": f"rate {r:.2f}"},
                             R[R.target_rate == r].pivot(index="seed", columns="model", values=f"profit_L{L}")))
        settings.append(({"strategy": "A_opt", "L": L, "setting": "r* from cal"},
                         O[O.L == L].pivot(index="seed", columns="model", values="test_profit")))
        for kind in ["raw", "platt"]:
            settings.append(({"strategy": "B_breakeven", "L": L, "setting": kind},
                             Bs[(Bs.L == L) & (Bs.pd_kind == kind)].pivot(index="seed", columns="model", values="profit")))
    pdiff, agree = [], []
    mw = {"ks": metric_wide["ks"], "auroc": metric_wide["auroc"]}
    for label, w in settings:
        w = w.loc[seeds, MODELS]
        pdiff += paired(w, label)
        agree.append(agreement(mw, w, label))
    pd.DataFrame(pdiff).to_csv(out / "m4_profit_paired_diff.csv", index=False)
    agree = pd.DataFrame(agree)
    agree.to_csv(out / "m4_rank_agreement.csv", index=False)

    # ---------------- 사람용 표(markdown) — 전부 위 CSV에서 생성
    md = [f"# 요약 표 (자동 생성 · seed {seeds[0]}~{seeds[-1]} · {len(seeds)}개 · 시험셋 고정)\n"]
    t = m3.pivot(index="model", columns="metric", values="mean")[["auroc", "ks", "brier", "brier_platt"]]
    sd = m3.pivot(index="model", columns="metric", values="sd")
    t1 = pd.DataFrame({"모델": t.index,
                       **{f"{c} 평균(SD)": [f"{t.loc[i, c]:.4f} ({sd.loc[i, c]:.4f})" for i in t.index]
                          for c in t.columns}})
    md += ["## M3 지표 평균(표준편차)\n", md_table(t1), ""]
    t2 = m3d.copy()
    t2["95% 구간"] = [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(t2.ci95_low, t2.ci95_high)]
    t2["양수 seed"] = [f"{p}/{n}" for p, n in zip(t2.n_pos, t2.n_seeds)]
    md += ["## M3 짝 차이(seed 부트스트랩 95% 구간 · 분할 · 학습 무작위성에 대한 안정성)\n",
           md_table(t2[["metric", "pair", "mean_diff", "95% 구간", "양수 seed"]], {"mean_diff": "+.4f"}), ""]
    md += ["## M4 기준선(시험셋 · 1인당 수익)\n", md_table(base[["policy", "L", "approval_rate", "profit"]]), ""]
    sa = pd.read_csv(out / "m4_strategyA_policy_summary.csv")
    md += [f"## M4 전략 A① 승인율 고정(보정 · 정책셋 기준 → 시험셋) · 22개 평균\n",
           md_table(sa[["model", "target_rate", "approval_rate", "approved_default_rate"] + [f"profit_L{L}_mean" for L in LOSSES]]), ""]
    sr = pd.read_csv(out / "m4_strategyA_rank_summary.csv")
    md += ["## M4 전략 A② 시험셋 정확 절단(순위 비교) · 22개 평균\n",
           md_table(sr[["model", "target_rate", "approved_default_rate"] + [f"profit_L{L}_mean" for L in LOSSES]]), ""]
    md += ["## M4 최적 승인율(보정 · 정책셋에서 선택 → 시험셋 평가) · 22개 평균\n",
           md_table(so[["model", "L", "r_star_cal_mean", "r_star_cal_min", "r_star_cal_max", "test_approval_rate",
                        "test_profit_mean", "posthoc_best_profit_mean"]]), "",
           "posthoc_best_profit_mean = 시험셋에서 직접 고른 최대 수익(사후 분석값 · 정책 평가 아님)\n"]
    md += ["## M4 전략 B 손익분기 PD < 1/(1+L) · 보정 전(raw) 대 Platt · 22개 평균\n",
           md_table(sb[["model", "pd_kind", "L", "approval_rate", "approved_default_rate", "profit_mean", "profit_sd"]]), ""]
    ag = agree.copy()
    keep = ["strategy", "L", "setting", "top1_same_as_ks", "full_rank_same_as_ks", "ties_ks", "top1_same_as_auroc",
            "full_rank_same_as_auroc", "sign_same_ks_CB", "sign_same_ks_BA", "sign_same_ks_CA", "n_seeds"]
    md += ["## M4 질문에 대한 직접 답: KS · AUROC 순위와 수익 순위가 같았던 seed 수(22개 중)\n",
           "top1 = 1위 모델이 같음 · full_rank = 세 모델 순위 전체가 같음 · ties = 동률이라 비교 제외 · "
           "sign_same_ks_XY = 모델 X−Y의 KS 차이와 수익 차이 부호가 같음\n",
           md_table(ag[keep]), ""]
    pdf = pd.DataFrame(pdiff)
    main = pdf[pdf.L == MAIN_LOSS].copy()
    main["95% 구간"] = [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(main.ci95_low, main.ci95_high)]
    main["양/음/동률"] = [f"{p}/{n}/{z}" for p, n, z in zip(main.n_pos, main.n_neg, main.n_tie)]
    md += [f"## M4 수익 짝 차이(L={MAIN_LOSS} · seed 부트스트랩 95% 구간)\n",
           md_table(main[["strategy", "setting", "pair", "mean_diff", "95% 구간", "양/음/동률"]], {"mean_diff": "+.4f"}), ""]
    pat = pd.read_csv(out / "m3_metric_rank_patterns.csv")
    md += ["## 참고: seed별 지표 순위 패턴\n", md_table(pat), ""]
    (out / "summary_tables.md").write_text("\n".join(md), encoding="utf-8")
    write_json(out / "run.json", run_metadata({"src": str(args.src), "boot_reps": BOOT_REPS, "boot_seed": BOOT_SEED,
                                               "seeds": [int(s) for s in seeds]}))
    print("written", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
