#!/usr/bin/env python3
"""
Step 2: RDKit Molecular Descriptors, Druglikeness (Lipinski/QED/PAINS),
Ligand Efficiency (LE/LLE), Bemis-Murcko Scaffolds, and Chemical Space Profiling.

Inputs:
    data/processed/inha_ic50_curated.csv
Outputs:
    data/processed/inha_featurized.csv
    results/tables/active_vs_inactive_stats.csv
    results/tables/top15_lead_candidates_inha.csv
    results/figures/fig1_chemspace_and_druglikeness.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, Lipinski, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import mannwhitneyu

RDLogger.DisableLog("rdApp.*")


def build_pains_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_A)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_B)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_C)
    return FilterCatalog.FilterCatalog(params)


def compute_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    pains_cat = build_pains_catalog()
    rows = []
    for _, row in df.iterrows():
        smi = row["parent_smiles"]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        rot_bonds = Lipinski.NumRotatableBonds(mol)
        ring_count = rdMolDescriptors.CalcNumRings(mol)
        arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
        fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
        heavy_atoms = mol.GetNumHeavyAtoms()
        heteroatoms = rdMolDescriptors.CalcNumHeteroatoms(mol)
        qed_score = QED.qed(mol)

        ro5_violations = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
        ro5_pass = ro5_violations <= 1
        veber_pass = (tpsa <= 140.0) and (rot_bonds <= 10)

        pains_match = pains_cat.GetFirstMatch(mol)
        pains_alert = pains_match is not None
        pains_desc = pains_match.GetDescription() if pains_match else ""

        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if not scaffold:
            scaffold = "ACYCLIC"

        pic50 = float(row["pIC50"])
        le = (1.37 * pic50) / heavy_atoms if heavy_atoms > 0 else np.nan
        lle = pic50 - logp

        rows.append(
            {
                "inchikey": row["inchikey"],
                "MolWt": round(mw, 2),
                "LogP": round(logp, 3),
                "HBD": int(hbd),
                "HBA": int(hba),
                "TPSA": round(tpsa, 2),
                "RotBonds": int(rot_bonds),
                "RingCount": int(ring_count),
                "NumAromaticRings": int(arom_rings),
                "FractionCSP3": round(fsp3, 3),
                "HeavyAtomCount": int(heavy_atoms),
                "NumHeteroatoms": int(heteroatoms),
                "QED": round(qed_score, 4),
                "Lipinski_Violations": int(ro5_violations),
                "Lipinski_Pass": bool(ro5_pass),
                "Veber_Pass": bool(veber_pass),
                "PAINS_Alert": bool(pains_alert),
                "PAINS_Desc": pains_desc,
                "LE": round(le, 3),
                "LLE": round(lle, 3),
                "murcko_scaffold": scaffold,
            }
        )

    desc_df = pd.DataFrame(rows)
    return df.merge(desc_df, on="inchikey", how="inner")


def compute_group_stats(df: pd.DataFrame) -> pd.DataFrame:
    features = [
        "MolWt",
        "LogP",
        "TPSA",
        "HBD",
        "HBA",
        "RotBonds",
        "NumAromaticRings",
        "FractionCSP3",
        "QED",
        "LE",
        "LLE",
    ]
    act = df[df["is_active"] == 1]
    inact = df[df["is_active"] == 0]
    stats_rows = []
    for feat in features:
        u_stat, p_val = mannwhitneyu(act[feat].dropna(), inact[feat].dropna(), alternative="two-sided")
        stats_rows.append(
            {
                "descriptor": feat,
                "active_median": round(float(act[feat].median()), 3),
                "active_iqr": round(float(act[feat].quantile(0.75) - act[feat].quantile(0.25)), 3),
                "inactive_median": round(float(inact[feat].median()), 3),
                "inactive_iqr": round(float(inact[feat].quantile(0.75) - inact[feat].quantile(0.25)), 3),
                "mann_whitney_u": round(float(u_stat), 1),
                "p_value": float(f"{p_val:.3e}"),
                "significant_p05": bool(p_val < 0.05),
            }
        )
    return pd.DataFrame(stats_rows)


def make_figure1(df: pd.DataFrame, stats_df: pd.DataFrame, out_path: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    fig.subplots_adjust(hspace=0.34, wspace=0.28)

    # Panel A: pIC50 distribution
    ax = axes[0, 0]
    inact_vals = df.loc[df["is_active"] == 0, "pIC50"]
    act_vals = df.loc[df["is_active"] == 1, "pIC50"]
    bins = np.linspace(df["pIC50"].min() - 0.1, df["pIC50"].max() + 0.1, 24)
    ax.hist(inact_vals, bins=bins, color="#94a3b8", edgecolor="white", alpha=0.85, label=f"Inactive (<6.0, n={len(inact_vals)})")
    ax.hist(act_vals, bins=bins, color="#0f766e", edgecolor="white", alpha=0.85, label=f"Active (≥6.0, n={len(act_vals)})")
    ax.axvline(6.0, color="#b91c1c", linestyle="--", linewidth=1.8, label="Activity threshold (1 μM)")
    ax.set_title("A. Curated Mtb InhA Potency Distribution (n = 339)", fontweight="bold", pad=10)
    ax.set_xlabel("pIC50 (-log10 IC50 [M])")
    ax.set_ylabel("Number of Compounds")
    ax.legend(frameon=True, fontsize=9, loc="upper right")

    # Panel B: Chemical Space (MolWt vs LogP) with Lipinski Ro5 box
    ax = axes[0, 1]
    clean = df[~df["PAINS_Alert"]]
    pains = df[df["PAINS_Alert"]]
    sc = ax.scatter(
        clean["MolWt"],
        clean["LogP"],
        c=clean["pIC50"],
        cmap="viridis",
        s=36,
        alpha=0.82,
        edgecolors="white",
        linewidth=0.4,
        label="PAINS-free",
    )
    if len(pains) > 0:
        ax.scatter(
            pains["MolWt"],
            pains["LogP"],
            marker="X",
            s=65,
            color="#dc2626",
            edgecolors="black",
            linewidth=0.5,
            zorder=5,
            label=f"PAINS alert (n={len(pains)})",
        )
    # Lipinski Ro5 shaded region (strictly MW <= 500 AND LogP <= 5)
    from matplotlib.patches import Rectangle
    x_lo, x_hi = 80, df["MolWt"].max() + 40
    y_lo, y_hi = df["LogP"].min() - 0.6, df["LogP"].max() + 0.6
    ax.add_patch(
        Rectangle((x_lo, y_lo), 500 - x_lo, 5.0 - y_lo, facecolor="#ecfdf5", edgecolor="none", alpha=0.55, zorder=0)
    )
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.axvline(500, color="#047857", linestyle="--", linewidth=1.3)
    ax.axhline(5.0, color="#047857", linestyle="--", linewidth=1.3)
    ax.text(
        105,
        y_lo + 0.35,
        "Lipinski Ro5 Window\n(MW ≤ 500, LogP ≤ 5)",
        fontsize=8.5,
        color="#065f46",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#10b981", alpha=0.92),
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("pIC50", fontsize=9)
    ax.set_title("B. Chemical Space & Lipinski Rule-of-5 Compliance", fontweight="bold", pad=10)
    ax.set_xlabel("Molecular Weight (Da)")
    ax.set_ylabel("Calculated LogP (Wildman-Crippen)")
    ax.legend(frameon=True, fontsize=8.5, loc="lower right")

    # Panel C: Medicinal Chemistry Lead-Optimization Map (LogP vs pIC50 with LLE isolines)
    ax = axes[1, 0]
    x_min, x_max = df["LogP"].min() - 0.5, df["LogP"].max() + 0.5
    xs = np.linspace(x_min, x_max, 100)
    for lle_val, ls, col in [(3, ":", "#64748b"), (5, "--", "#047857")]:
        ax.plot(xs, xs + lle_val, linestyle=ls, color=col, linewidth=1.5, zorder=1)
    ax.text(-1.45, 3.65, "LLE = 5", fontsize=8.5, color="#047857", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax.text(0.65, 3.65, "LLE = 3", fontsize=8.5, color="#475569", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))

    sc2 = ax.scatter(
        df["LogP"],
        df["pIC50"],
        c=df["QED"],
        cmap="plasma",
        s=38,
        alpha=0.85,
        edgecolors="white",
        linewidth=0.4,
        zorder=3,
    )
    cbar2 = fig.colorbar(sc2, ax=ax, pad=0.02)
    cbar2.set_label("QED (Druglikeness)", fontsize=9)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(3.1, 9.1)
    ax.set_title("C. Lipophilic Ligand Efficiency (LLE = pIC50 - LogP)", fontweight="bold", pad=10)
    ax.set_xlabel("Calculated LogP")
    ax.set_ylabel("pIC50")

    # Panel D: Key Physicochemical Drivers (Active vs Inactive)
    ax = axes[1, 1]
    key_feats = ["LogP", "TPSA", "QED", "FractionCSP3"]
    # Z-score normalize for clean multi-descriptor comparison on shared axis
    plot_rows = []
    for f in key_feats:
        mu = df[f].mean()
        sd = df[f].std()
        for _, r in df.iterrows():
            plot_rows.append(
                {
                    "Descriptor": f,
                    "Z-score": (r[f] - mu) / sd,
                    "Class": "Active (≥6)" if r["is_active"] == 1 else "Inactive (<6)",
                }
            )
    plot_df = pd.DataFrame(plot_rows)
    sns.boxplot(
        data=plot_df,
        x="Descriptor",
        y="Z-score",
        hue="Class",
        palette={"Active (≥6)": "#0f766e", "Inactive (<6)": "#cbd5e1"},
        width=0.62,
        fliersize=2.5,
        ax=ax,
    )
    # Annotate Mann-Whitney significance stars cleanly above whiskers
    stat_lookup = stats_df.set_index("descriptor")["p_value"].to_dict()
    for idx, f in enumerate(key_feats):
        pval = stat_lookup[f]
        stars = "***" if pval < 1e-3 else ("**" if pval < 1e-2 else ("*" if pval < 0.05 else "ns"))
        ax.text(idx, 3.55, stars, ha="center", va="bottom", fontsize=10, fontweight="bold", color="#1e293b")

    ax.axhline(0, color="#64748b", linestyle=":", linewidth=1.0)
    ax.set_ylim(-3.1, 4.15)
    ax.set_title("D. Active vs. Inactive Descriptor Shift (Z-scored)", fontweight="bold", pad=10)
    ax.set_xlabel("")
    ax.set_ylabel("Standardized Value (Z-score)")
    ax.legend(title="", frameon=True, fontsize=8.5, loc="lower right")

    fig.suptitle(
        "Mycobacterium tuberculosis InhA (CHEMBL1849): Chemical Space & Druglikeness Profiling",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute RDKit descriptors and chemical space profiles for InhA.")
    parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    curated_path = root / "data" / "processed" / "inha_ic50_curated.csv"
    out_feat_path = root / "data" / "processed" / "inha_featurized.csv"
    stats_path = root / "results" / "tables" / "active_vs_inactive_stats.csv"
    leads_path = root / "results" / "tables" / "top15_lead_candidates_inha.csv"
    fig_path = root / "results" / "figures" / "fig1_chemspace_and_druglikeness.png"

    df = pd.read_csv(curated_path)
    feat_df = compute_descriptors(df)
    feat_df.to_csv(out_feat_path, index=False)

    stats_df = compute_group_stats(feat_df)
    stats_df.to_csv(stats_path, index=False)

    # Identify top medicinal-chemistry lead-like candidates
    leads = (
        feat_df[
            (feat_df["is_active"] == 1)
            & (feat_df["Lipinski_Pass"])
            & (feat_df["Veber_Pass"])
            & (~feat_df["PAINS_Alert"])
        ]
        .sort_values(["LLE", "pIC50"], ascending=[False, False])
        .head(15)[
            [
                "molecule_chembl_id",
                "pIC50",
                "ic50_median_nM",
                "MolWt",
                "LogP",
                "TPSA",
                "QED",
                "LE",
                "LLE",
                "Lipinski_Violations",
                "parent_smiles",
            ]
        ]
    )
    leads.to_csv(leads_path, index=False)

    make_figure1(feat_df, stats_df, fig_path)

    n_total = len(feat_df)
    n_ro5 = int(feat_df["Lipinski_Pass"].sum())
    n_veber = int(feat_df["Veber_Pass"].sum())
    n_pains = int(feat_df["PAINS_Alert"].sum())
    n_scaffolds = int(feat_df["murcko_scaffold"].nunique())

    print("--- RDKit Cheminformatics & Druglikeness Summary ---")
    print(f"Total compounds featurized: {n_total}")
    print(f"Unique Bemis-Murcko scaffolds: {n_scaffolds}")
    print(f"Lipinski Ro5 pass (<=1 violation): {n_ro5}/{n_total} ({100*n_ro5/n_total:.1f}%)")
    print(f"Veber oral bioavailability pass:   {n_veber}/{n_total} ({100*n_veber/n_total:.1f}%)")
    print(f"PAINS structural alerts flagged:   {n_pains}/{n_total} ({100*n_pains/n_total:.1f}%)")
    print(f"Mean QED: {feat_df['QED'].mean():.3f} | Actives median LLE: {feat_df.loc[feat_df['is_active']==1, 'LLE'].median():.2f}")
    print("\n--- Mann-Whitney U (Active vs. Inactive) ---")
    print(stats_df[["descriptor", "active_median", "inactive_median", "p_value", "significant_p05"]].to_string(index=False))
    print(f"\nSaved:\n  - {out_feat_path}\n  - {stats_path}\n  - {leads_path}\n  - {fig_path}")


if __name__ == "__main__":
    main()
