#!/usr/bin/env python3
"""
Step 3: Rigorous QSAR Modeling & Virtual Screening Benchmark for M. tuberculosis InhA.

Evaluates interpretable regression (pIC50) and classification (Active >= 6.0) models
under both 5-fold Random CV and strict 5-fold Bemis-Murcko Scaffold CV (GroupKFold),
including:
  - ECFP4 (Morgan radius=2, 1024-bit) + 11 RDKit physicochemical descriptors
  - Physicochemical-only interpretable baseline + permutation importance
  - Y-randomization control (OECD QSAR validation principle)
  - Applicability Domain analysis via nearest-neighbor Tanimoto similarity
  - Virtual screening Enrichment Factor at Top 10% (EF10%)

Outputs:
  results/tables/qsar_model_benchmark.csv
  results/tables/qsar_scaffold_oof_predictions.csv
  results/tables/physchem_permutation_importance.csv
  results/figures/fig2_qsar_benchmark_and_ad.png
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

PHYSCHEM_COLS = [
    "MolWt",
    "LogP",
    "HBD",
    "HBA",
    "TPSA",
    "RotBonds",
    "RingCount",
    "NumAromaticRings",
    "FractionCSP3",
    "HeavyAtomCount",
    "NumHeteroatoms",
]


def compute_ecfp4(smiles_list: list[str], radius: int = 2, n_bits: int = 1024):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps = []
    arr = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        fp = gen.GetFingerprint(mol)
        fps.append(fp)
        DataStructs.ConvertToNumpyArray(fp, arr[i])
    return arr, fps


def enrichment_factor(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.10) -> float:
    n = len(y_true)
    n_top = max(1, int(np.ceil(n * frac)))
    order = np.argsort(-y_score)
    hits_top = y_true[order[:n_top]].sum()
    base_rate = y_true.mean()
    if base_rate == 0:
        return 0.0
    return float((hits_top / n_top) / base_rate)


def eval_regression_cv(model, X: np.ndarray, y: np.ndarray, splitter, groups=None) -> tuple[dict, np.ndarray]:
    oof = np.zeros(len(y), dtype=float)
    splits = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for tr_idx, te_idx in splits:
        model.fit(X[tr_idx], y[tr_idx])
        oof[te_idx] = model.predict(X[te_idx])
    metrics = {
        "r2": round(float(r2_score(y, oof)), 4),
        "rmse": round(float(root_mean_squared_error(y, oof)), 4),
        "mae": round(float(mean_absolute_error(y, oof)), 4),
        "spearman_rho": round(float(spearmanr(y, oof).statistic), 4),
    }
    return metrics, oof


def eval_classification_cv(model, X: np.ndarray, y: np.ndarray, splitter, groups=None) -> tuple[dict, np.ndarray]:
    oof_prob = np.zeros(len(y), dtype=float)
    splits = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for tr_idx, te_idx in splits:
        model.fit(X[tr_idx], y[tr_idx])
        oof_prob[te_idx] = model.predict_proba(X[te_idx])[:, 1]
    oof_pred = (oof_prob >= 0.5).astype(int)
    metrics = {
        "roc_auc": round(float(roc_auc_score(y, oof_prob)), 4),
        "pr_auc": round(float(average_precision_score(y, oof_prob)), 4),
        "f1": round(float(f1_score(y, oof_pred)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(y, oof_pred)), 4),
        "ef_10pct": round(enrichment_factor(y, oof_prob, 0.10), 2),
    }
    return metrics, oof_prob


def compute_oof_max_tanimoto(fps: list, splitter, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """For each compound in scaffold CV, compute max ECFP4 Tanimoto similarity to its training fold."""
    max_sim = np.zeros(len(fps), dtype=float)
    for tr_idx, te_idx in splitter.split(X, y, groups):
        tr_fps = [fps[i] for i in tr_idx]
        for j in te_idx:
            sims = DataStructs.BulkTanimotoSimilarity(fps[j], tr_fps)
            max_sim[j] = float(max(sims)) if sims else 0.0
    return max_sim


def make_figure2(
    bench_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]],
    y_rand_r2: float,
    out_path: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.8))
    fig.subplots_adjust(hspace=0.36, wspace=0.28)

    # Panel A: Random CV vs Scaffold CV R2 across models
    ax = axes[0, 0]
    reg_df = bench_df[bench_df["task"] == "Regression"].copy()
    model_order = [
        "Ridge (ECFP4+Desc)",
        "RF (PhysChem Only)",
        "RF (ECFP4+Desc)",
        "ExtraTrees (ECFP4+Desc)",
        "SVR-RBF (ECFP4+Desc)",
    ]
    reg_df = reg_df[reg_df["model"].isin(model_order)]
    sns.barplot(
        data=reg_df,
        y="model",
        x="r2",
        hue="split",
        order=model_order,
        palette={"Random 5-Fold CV": "#94a3b8", "Scaffold 5-Fold CV": "#0f766e"},
        ax=ax,
    )
    ax.axvline(0, color="#334155", linewidth=0.9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=8.5, fontweight="bold")
    ax.set_xlim(0, 0.92)
    ax.set_title("A. Regression Performance: Random vs. Scaffold CV", fontweight="bold", pad=10)
    ax.set_xlabel("Cross-Validated R² (pIC50)")
    ax.set_ylabel("")
    ax.legend(title="", frameon=True, fontsize=8.5, loc="lower right")

    # Panel B: Predicted vs Experimental pIC50 (Best Scaffold CV Model)
    ax = axes[0, 1]
    y_true = oof_df["pIC50"].values
    y_pred = oof_df["pred_pIC50_best"].values
    act_mask = oof_df["is_active"].values == 1

    ax.scatter(
        y_true[~act_mask],
        y_pred[~act_mask],
        color="#64748b",
        alpha=0.75,
        s=34,
        edgecolors="white",
        linewidth=0.4,
        label="Inactive (<6.0)",
    )
    ax.scatter(
        y_true[act_mask],
        y_pred[act_mask],
        color="#0f766e",
        alpha=0.85,
        s=38,
        edgecolors="white",
        linewidth=0.4,
        label="Active (≥6.0)",
    )
    lims = [3.2, 9.0]
    ax.plot(lims, lims, color="#0f172a", linestyle="-", linewidth=1.3, label="Ideal (y = x)")
    ax.fill_between(lims, [l - 1.0 for l in lims], [l + 1.0 for l in lims], color="#cbd5e1", alpha=0.22, label="±1.0 log unit")

    r2_val = r2_score(y_true, y_pred)
    rmse_val = root_mean_squared_error(y_true, y_pred)
    rho_val = spearmanr(y_true, y_pred).statistic
    ax.text(
        3.45,
        8.65,
        f"Scaffold 5-Fold CV:\nR² = {r2_val:.3f} | RMSE = {rmse_val:.2f}\nSpearman ρ = {rho_val:.3f}\nY-rand R² = {y_rand_r2:.2f}",
        fontsize=8.5,
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#0f766e", alpha=0.92),
    )
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title("B. Scaffold-CV Predicted vs. Observed pIC50", fontweight="bold", pad=10)
    ax.set_xlabel("Experimental pIC50 (ChEMBL)")
    ax.set_ylabel("Predicted pIC50 (Out-of-Fold)")
    ax.legend(frameon=True, fontsize=8, loc="lower right")

    # Panel C: ROC Curves (Scaffold 5-Fold CV)
    ax = axes[1, 0]
    styles = {
        "Best ECFP4+Desc": ("#0f766e", "-", 2.3),
        "PhysChem Only": ("#2563eb", "--", 1.8),
        "Y-Randomized Control": ("#dc2626", ":", 1.8),
    }
    for label, (fpr, tpr, auc_val) in roc_data.items():
        col, ls, lw = styles[label]
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{label} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_title("C. Virtual Screening Classification ROC (Scaffold CV)", fontweight="bold", pad=10)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.legend(frameon=True, fontsize=8.5, loc="lower right")

    # Panel D: Applicability Domain (Nearest-Neighbor Tanimoto vs Prediction Error)
    ax = axes[1, 1]
    bins = [0.0, 0.35, 0.50, 0.70, 1.01]
    labels = ["< 0.35\n(Novel)", "0.35–0.50\n(Moderate)", "0.50–0.70\n(Close)", "≥ 0.70\n(Analog)"]
    oof_df = oof_df.copy()
    oof_df["sim_bin"] = pd.cut(oof_df["max_tanimoto_to_train"], bins=bins, labels=labels, right=False)
    oof_df["abs_error"] = np.abs(oof_df["pIC50"] - oof_df["pred_pIC50_best"])

    bin_stats = oof_df.groupby("sim_bin", observed=False)["abs_error"].agg(["count", "mean", "median"]).reset_index()
    sns.boxplot(
        data=oof_df,
        x="sim_bin",
        y="abs_error",
        color="#ccfbf1",
        width=0.52,
        fliersize=2.8,
        ax=ax,
    )
    # Overlay mean MAE points
    ax.plot(
        range(len(bin_stats)),
        bin_stats["mean"].values,
        color="#0f766e",
        marker="D",
        markersize=6.5,
        linewidth=1.8,
        label="Bin MAE",
        zorder=5,
    )
    for idx, row in bin_stats.iterrows():
        ax.text(
            idx,
            row["mean"] + 0.14,
            f"MAE={row['mean']:.2f}\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.8),
        )
    ax.set_ylim(0, max(2.8, oof_df["abs_error"].max() + 0.45))
    ax.set_title("D. Applicability Domain: Error vs. Nearest Train Similarity", fontweight="bold", pad=10)
    ax.set_xlabel("Max ECFP4 Tanimoto Similarity to Training Fold")
    ax.set_ylabel("Absolute Prediction Error (|ΔpIC50|)")
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.suptitle(
        "M. tuberculosis InhA QSAR Modeling: Scaffold-Split Generalization & Applicability Domain",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark scaffold-split QSAR models for Mtb InhA.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    feat_path = root / "data" / "processed" / "inha_featurized.csv"
    table_dir = root / "results" / "tables"
    fig_path = root / "results" / "figures" / "fig2_qsar_benchmark_and_ad.png"

    df = pd.read_csv(feat_path)
    y_reg = df["pIC50"].values.astype(float)
    y_cls = df["is_active"].values.astype(int)
    groups = df["murcko_scaffold"].values

    X_fp, fps = compute_ecfp4(df["parent_smiles"].tolist(), radius=2, n_bits=1024)
    X_desc = df[PHYSCHEM_COLS].values.astype(np.float32)
    X_comb = np.hstack([X_fp, X_desc])

    rand_kf = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    scaf_kf = GroupKFold(n_splits=5)
    rand_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    scaf_skf = StratifiedGroupKFold(n_splits=5)

    reg_models = [
        ("Ridge (ECFP4+Desc)", X_comb, Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=100.0))])),
        ("RF (PhysChem Only)", X_desc, RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=args.seed, n_jobs=1)),
        ("RF (ECFP4+Desc)", X_comb, RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features="sqrt", random_state=args.seed, n_jobs=1)),
        ("ExtraTrees (ECFP4+Desc)", X_comb, ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, max_features="sqrt", random_state=args.seed, n_jobs=1)),
        ("SVR-RBF (ECFP4+Desc)", X_comb, Pipeline([("sc", StandardScaler()), ("m", SVR(C=3.0, epsilon=0.1))])),
    ]

    cls_models = [
        ("LogReg (ECFP4+Desc)", X_comb, Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.1, max_iter=1000))])),
        ("RF (PhysChem Only)", X_desc, RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=args.seed, n_jobs=1)),
        ("RF (ECFP4+Desc)", X_comb, RandomForestClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=args.seed, n_jobs=1)),
        ("ExtraTrees (ECFP4+Desc)", X_comb, ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=args.seed, n_jobs=1)),
        ("SVC-RBF (ECFP4+Desc)", X_comb, Pipeline([("sc", StandardScaler()), ("m", SVC(C=2.0, probability=True, class_weight="balanced", random_state=args.seed))])),
    ]

    bench_rows = []
    scaf_reg_oofs: dict[str, np.ndarray] = {}
    scaf_cls_oofs: dict[str, np.ndarray] = {}

    print("Running 5-Fold Regression CV (Random vs. Bemis-Murcko Scaffold)...", flush=True)
    for name, X_mat, mdl in reg_models:
        m_rand, _ = eval_regression_cv(mdl, X_mat, y_reg, rand_kf, groups=None)
        bench_rows.append({"task": "Regression", "split": "Random 5-Fold CV", "model": name, **m_rand})

        m_scaf, oof_s = eval_regression_cv(mdl, X_mat, y_reg, scaf_kf, groups=groups)
        bench_rows.append({"task": "Regression", "split": "Scaffold 5-Fold CV", "model": name, **m_scaf})
        scaf_reg_oofs[name] = oof_s

    print("Running 5-Fold Classification CV (Random vs. Bemis-Murcko Scaffold)...", flush=True)
    for name, X_mat, mdl in cls_models:
        m_rand, _ = eval_classification_cv(mdl, X_mat, y_cls, rand_skf, groups=None)
        bench_rows.append({"task": "Classification", "split": "Random 5-Fold CV", "model": name, **m_rand})

        m_scaf, oof_p = eval_classification_cv(mdl, X_mat, y_cls, scaf_skf, groups=groups)
        bench_rows.append({"task": "Classification", "split": "Scaffold 5-Fold CV", "model": name, **m_scaf})
        scaf_cls_oofs[name] = oof_p

    bench_df = pd.DataFrame(bench_rows)

    # Identify best scaffold-split regression and classification models
    best_reg_row = (
        bench_df[(bench_df["task"] == "Regression") & (bench_df["split"] == "Scaffold 5-Fold CV")]
        .sort_values("r2", ascending=False)
        .iloc[0]
    )
    best_cls_row = (
        bench_df[(bench_df["task"] == "Classification") & (bench_df["split"] == "Scaffold 5-Fold CV")]
        .sort_values("roc_auc", ascending=False)
        .iloc[0]
    )
    best_reg_name = best_reg_row["model"]
    best_cls_name = best_cls_row["model"]

    # Y-randomization sanity check (5 shuffles on RF with sqrt features — fast & rigorous)
    print("Running Y-randomization sanity check (5x)...", flush=True)
    rng = np.random.default_rng(args.seed)
    y_rand_r2s = []
    y_rand_aucs = []
    last_y_rand_prob = None
    last_y_rand_cls = None
    for s in range(5):
        y_reg_shuf = rng.permutation(y_reg)
        m_yr, _ = eval_regression_cv(
            RandomForestRegressor(n_estimators=100, min_samples_leaf=2, max_features="sqrt", random_state=args.seed + s, n_jobs=1),
            X_comb,
            y_reg_shuf,
            scaf_kf,
            groups=groups,
        )
        y_rand_r2s.append(m_yr["r2"])

        y_cls_shuf = rng.permutation(y_cls)
        m_yc, p_yc = eval_classification_cv(
            RandomForestClassifier(n_estimators=100, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=args.seed + s, n_jobs=1),
            X_comb,
            y_cls_shuf,
            scaf_skf,
            groups=groups,
        )
        y_rand_aucs.append(m_yc["roc_auc"])
        last_y_rand_prob = p_yc
        last_y_rand_cls = y_cls_shuf

    mean_yrand_r2 = float(np.mean(y_rand_r2s))
    mean_yrand_auc = float(np.mean(y_rand_aucs))

    # Append Y-randomization summary rows
    bench_df = pd.concat(
        [
            bench_df,
            pd.DataFrame(
                [
                    {"task": "Regression", "split": "Y-Randomization (5x)", "model": "RF (Shuffled Y)", "r2": round(mean_yrand_r2, 4)},
                    {"task": "Classification", "split": "Y-Randomization (5x)", "model": "RF (Shuffled Y)", "roc_auc": round(mean_yrand_auc, 4)},
                ]
            ),
        ],
        ignore_index=True,
    )
    bench_path = table_dir / "qsar_model_benchmark.csv"
    bench_df.to_csv(bench_path, index=False)

    # Applicability Domain: max Tanimoto to training fold in Scaffold CV
    max_tan = compute_oof_max_tanimoto(fps, scaf_kf, X_comb, y_reg, groups)
    oof_df = df[["molecule_chembl_id", "inchikey", "pIC50", "is_active", "murcko_scaffold", "MolWt", "LogP", "TPSA", "QED", "PAINS_Alert"]].copy()
    oof_df["pred_pIC50_best"] = np.round(scaf_reg_oofs[best_reg_name], 4)
    oof_df["pred_prob_active_best"] = np.round(scaf_cls_oofs[best_cls_name], 4)
    oof_df["abs_error"] = np.round(np.abs(oof_df["pIC50"] - oof_df["pred_pIC50_best"]), 4)
    oof_df["max_tanimoto_to_train"] = np.round(max_tan, 4)
    oof_path = table_dir / "qsar_scaffold_oof_predictions.csv"
    oof_df.to_csv(oof_path, index=False)

    # Permutation importance on interpretable Physicochemical RF across scaffold folds
    print("Computing scaffold-split permutation importance...", flush=True)
    imp_accum = np.zeros(len(PHYSCHEM_COLS), dtype=float)
    n_folds = 0
    for tr_idx, te_idx in scaf_kf.split(X_desc, y_reg, groups):
        rf_p = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=args.seed, n_jobs=1)
        rf_p.fit(X_desc[tr_idx], y_reg[tr_idx])
        perm = permutation_importance(rf_p, X_desc[te_idx], y_reg[te_idx], n_repeats=15, random_state=args.seed, scoring="r2")
        imp_accum += perm.importances_mean
        n_folds += 1
    imp_df = (
        pd.DataFrame({"descriptor": PHYSCHEM_COLS, "mean_scaffold_perm_importance_r2": np.round(imp_accum / n_folds, 4)})
        .sort_values("mean_scaffold_perm_importance_r2", ascending=False)
        .reset_index(drop=True)
    )
    imp_path = table_dir / "physchem_permutation_importance.csv"
    imp_df.to_csv(imp_path, index=False)

    # Build ROC curves for Panel C
    fpr_best, tpr_best, _ = roc_curve(y_cls, scaf_cls_oofs[best_cls_name])
    fpr_phy, tpr_phy, _ = roc_curve(y_cls, scaf_cls_oofs["RF (PhysChem Only)"])
    fpr_yr, tpr_yr, _ = roc_curve(last_y_rand_cls, last_y_rand_prob)
    roc_data = {
        "Best ECFP4+Desc": (fpr_best, tpr_best, float(roc_auc_score(y_cls, scaf_cls_oofs[best_cls_name]))),
        "PhysChem Only": (fpr_phy, tpr_phy, float(roc_auc_score(y_cls, scaf_cls_oofs["RF (PhysChem Only)"]))),
        "Y-Randomized Control": (fpr_yr, tpr_yr, float(roc_auc_score(last_y_rand_cls, last_y_rand_prob))),
    }

    make_figure2(bench_df, oof_df, roc_data, mean_yrand_r2, fig_path)

    print("\n=== QSAR REGRESSION BENCHMARK ===")
    print(bench_df[bench_df["task"] == "Regression"][["split", "model", "r2", "rmse", "mae", "spearman_rho"]].to_string(index=False))
    print("\n=== QSAR CLASSIFICATION BENCHMARK ===")
    print(bench_df[bench_df["task"] == "Classification"][["split", "model", "roc_auc", "pr_auc", "f1", "balanced_acc", "ef_10pct"]].to_string(index=False))
    print(f"\nBest Scaffold-CV Regressor:  {best_reg_name} (R2={best_reg_row['r2']}, RMSE={best_reg_row['rmse']}, rho={best_reg_row['spearman_rho']})")
    print(f"Best Scaffold-CV Classifier: {best_cls_name} (ROC-AUC={best_cls_row['roc_auc']}, PR-AUC={best_cls_row['pr_auc']}, EF10%={best_cls_row['ef_10pct']}x)")
    print(f"Y-Randomization Control (5x): R2={mean_yrand_r2:.3f}, ROC-AUC={mean_yrand_auc:.3f}")
    print("\n=== Top Physicochemical Drivers (Scaffold Permutation Importance) ===")
    print(imp_df.head(6).to_string(index=False))
    print("\n=== Applicability Domain (MAE by Max Train Tanimoto) ===")
    oof_df["in_ad"] = oof_df["max_tanimoto_to_train"] >= 0.40
    print(oof_df.groupby("in_ad")["abs_error"].agg(["count", "mean", "median"]).to_string())
    print(f"\nSaved:\n  - {bench_path}\n  - {oof_path}\n  - {imp_path}\n  - {fig_path}")


if __name__ == "__main__":
    main()
