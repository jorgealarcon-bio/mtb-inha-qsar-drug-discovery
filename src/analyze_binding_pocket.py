#!/usr/bin/env python3
"""
Step 4: 3D Binding-Pocket Structural Analysis of M. tuberculosis InhA
(Direct GSK Inhibitor Complex 4QXM & High-Resolution 4TZK) Linked to QSAR Drivers.

Downloads PDB structures 4QXM (InhA:GSK_SB713) and 4TZK (1.62 A InhA:direct inhibitor),
maps protein-ligand and cofactor-ligand contacts (<= 4.5 A) plus putative polar H-bond
contacts (<= 3.5 A), quantifies global and substrate-binding-loop (196-219) C-alpha RMSD,
and generates Figure 3 bridging 3D pocket chemistry with 2D QSAR feature importance.
"""

from __future__ import annotations

import argparse
import urllib.request
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio.PDB import PDBParser, Superimposer

warnings.filterwarnings("ignore")

HYDROPHOBIC_RES = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO"}
POLAR_RES = {"SER", "THR", "ASN", "GLN", "TYR", "CYS", "GLY"}
CHARGED_RES = {"ASP", "GLU", "LYS", "ARG", "HIS"}
SOLVENT_OR_BUFFER = {"HOH", "SO4", "PO4", "GOL", "EDO", "DMS", "CL", "NA", "MG", "ZN", "ACT", "MPD", "PEG"}


def download_pdb(pdb_id: str, dest: Path) -> Path:
    if not dest.exists():
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
        urllib.request.urlretrieve(url, dest)
    return dest


def classify_residue(resname: str) -> str:
    if resname in HYDROPHOBIC_RES:
        return "Hydrophobic"
    if resname in POLAR_RES:
        return "Polar"
    if resname in CHARGED_RES:
        return "Charged"
    if resname in {"NAD", "NAI", "NDP"}:
        return "Cofactor (NAD)"
    return "Other"


def heavy_atoms(res):
    return [a for a in res.get_atoms() if (a.element or "").strip().upper() != "H"]


def polar_atoms(res):
    return [a for a in res.get_atoms() if (a.element or "").strip().upper() in {"N", "O", "S"}]


def min_dist(atoms_a, atoms_b) -> float:
    if not atoms_a or not atoms_b:
        return float("inf")
    ca = np.array([a.get_coord() for a in atoms_a])
    cb = np.array([b.get_coord() for b in atoms_b])
    diff = ca[:, None, :] - cb[None, :, :]
    return float(np.sqrt(np.sum(diff * diff, axis=-1)).min())


def analyze_complex(pdb_path: Path, pdb_id: str, chain_id: str = "A", cutoff: float = 4.5):
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure(pdb_id, str(pdb_path))
    chain = struct[0][chain_id]

    protein_res = []
    cofactors = []
    ligands = []

    for res in chain.get_residues():
        hetflag = res.id[0]
        rname = res.get_resname().strip()
        if hetflag == " ":
            protein_res.append(res)
        elif rname in {"NAD", "NAI", "NDP"}:
            cofactors.append(res)
        elif rname not in SOLVENT_OR_BUFFER and len(heavy_atoms(res)) >= 10:
            ligands.append(res)

    if not ligands:
        raise RuntimeError(f"No direct small-molecule ligand found in {pdb_id} chain {chain_id}.")

    # Pick largest organic inhibitor in chain A
    ligand = max(ligands, key=lambda r: len(heavy_atoms(r)))
    lig_name = ligand.get_resname().strip()
    lig_heavy = heavy_atoms(ligand)
    lig_polar = polar_atoms(ligand)

    contacts = []
    for res in protein_res + cofactors:
        rname = res.get_resname().strip()
        resnum = int(res.id[1])
        d_min = min_dist(heavy_atoms(res), lig_heavy)
        if d_min <= cutoff:
            d_pol = min_dist(polar_atoms(res), lig_polar)
            contacts.append(
                {
                    "pdb_id": pdb_id,
                    "ligand_id": lig_name,
                    "res_label": f"{rname}{resnum}" if res in protein_res else f"{rname}(cofactor)",
                    "resname": rname,
                    "resnum": resnum,
                    "chemical_class": classify_residue(rname),
                    "min_heavy_dist_A": round(d_min, 2),
                    "min_polar_dist_A": round(d_pol, 2) if np.isfinite(d_pol) else np.nan,
                    "putative_hbond": bool(d_pol <= 3.5),
                }
            )

    df = pd.DataFrame(contacts).sort_values("min_heavy_dist_A").reset_index(drop=True)
    return df, lig_name, len(lig_heavy), protein_res


def calc_rmsd_between(res_list_a, res_list_b, subset_range: tuple[int, int] | None = None) -> tuple[float, int]:
    map_a = {int(r.id[1]): r["CA"] for r in res_list_a if "CA" in r}
    map_b = {int(r.id[1]): r["CA"] for r in res_list_b if "CA" in r}
    shared = sorted(set(map_a) & set(map_b))
    if subset_range is not None:
        lo, hi = subset_range
        shared = [i for i in shared if lo <= i <= hi]
    atoms_a = [map_a[i] for i in shared]
    atoms_b = [map_b[i] for i in shared]
    sup = Superimposer()
    sup.set_atoms(atoms_a, atoms_b)
    return float(sup.rms), len(shared)


def make_figure3(
    df_4qxm: pd.DataFrame,
    df_4tzk: pd.DataFrame,
    imp_df: pd.DataFrame,
    lig_4qxm: str,
    lig_4tzk: str,
    out_path: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.42)

    # Panel A: Binding pocket contact residues in 4QXM (GSK direct inhibitor)
    ax = axes[0]
    plot_df = df_4qxm.head(18).iloc[::-1].copy()
    palette = {
        "Hydrophobic": "#d97706",
        "Polar": "#0f766e",
        "Charged": "#2563eb",
        "Cofactor (NAD)": "#7c3aed",
        "Other": "#64748b",
    }
    colors = [palette.get(c, "#64748b") for c in plot_df["chemical_class"]]
    bars = ax.barh(plot_df["res_label"], plot_df["min_heavy_dist_A"], color=colors, edgecolor="white", height=0.72)

    shared_set = set(df_4tzk["res_label"])
    for bar, (_, row) in zip(bars, plot_df.iterrows()):
        w = bar.get_width()
        tags = []
        if row["putative_hbond"]:
            tags.append("H-bond")
        if row["res_label"] in shared_set:
            tags.append("4TZK")
        suffix = f" ({', '.join(tags)})" if tags else ""
        ax.text(w + 0.06, bar.get_y() + bar.get_height() / 2, f"{w:.2f} Å{suffix}", va="center", fontsize=8.0, color="#0f172a")

    ax.axvline(3.5, color="#0f766e", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.text(
        4.95,
        len(plot_df) - 1.35,
        "H-bond cutoff\n(≤ 3.5 Å)",
        fontsize=8.0,
        color="#0f766e",
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#0f766e", alpha=0.9),
    )
    ax.set_xlim(0, 6.2)
    ax.set_title(f"A. InhA 3D Binding Pocket Contacts — 4QXM ({lig_4qxm}, GSK)", fontweight="bold", pad=10)
    ax.set_xlabel("Minimum Heavy-Atom Distance to Direct Inhibitor (Å)")
    ax.set_ylabel("Active-Site Residue / Cofactor")

    # Custom legend for present chemical classes
    from matplotlib.patches import Patch
    present_classes = [k for k in ["Hydrophobic", "Polar", "Charged", "Cofactor (NAD)"] if k in set(plot_df["chemical_class"])]
    legend_handles = [Patch(facecolor=palette[k], label=k) for k in present_classes]
    ax.legend(handles=legend_handles, title="Contact Type", frameon=True, fontsize=8.2, title_fontsize=8.5, loc="lower right")

    # Panel B: 2D QSAR Physicochemical Drivers (Scaffold Permutation Importance)
    ax = axes[1]
    top_imp = imp_df.head(8).iloc[::-1].copy()
    bar_cols = ["#0f766e" if v >= 0.05 else "#94a3b8" for v in top_imp["mean_scaffold_perm_importance_r2"]]
    bars2 = ax.barh(
        top_imp["descriptor"],
        top_imp["mean_scaffold_perm_importance_r2"],
        color=bar_cols,
        edgecolor="white",
        height=0.68,
    )
    for bar in bars2:
        w = bar.get_width()
        ax.text(w + 0.004, bar.get_y() + bar.get_height() / 2, f"+{w:.3f}", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")

    ax.set_xlim(0, top_imp["mean_scaffold_perm_importance_r2"].max() * 1.28)
    ax.set_title("B. 2D QSAR Drivers (Scaffold Permutation ΔR²)", fontweight="bold", pad=10)
    ax.set_xlabel("Mean R² Drop on Unseen Scaffolds")
    ax.set_ylabel("RDKit Physicochemical Descriptor")
    ax.text(
        0.96,
        0.06,
        "Structure–QSAR Link:\n• RotBonds/MW span elongated channel\n• TPSA/Heteroatoms anchor NAD+ & Met98\n• Hydrophobic residues (Phe149, Met161,\n  Met199, Leu207) line fatty-acyl pocket",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1", alpha=0.95),
    )

    fig.suptitle(
        "Structure–Activity Integration: Linking Mtb InhA 3D Binding Pocket to QSAR Features",
        fontsize=13.8,
        fontweight="bold",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze 3D binding pocket of Mtb InhA (4QXM and 4TZK).")
    parser.add_argument("--cutoff", type=float, default=4.5)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    table_dir = root / "results" / "tables"
    fig_path = root / "results" / "figures" / "fig3_inha_3d_pocket_link.png"

    p_4qxm = download_pdb("4QXM", raw_dir / "4QXM.pdb")
    p_4tzk = download_pdb("4TZK", raw_dir / "4TZK.pdb")

    df_4qxm, lig_4qxm, n_atoms_4qxm, res_4qxm = analyze_complex(p_4qxm, "4QXM", "A", args.cutoff)
    df_4tzk, lig_4tzk, n_atoms_4tzk, res_4tzk = analyze_complex(p_4tzk, "4TZK", "A", args.cutoff)

    df_4qxm.to_csv(table_dir / "inha_4qxm_pocket_contacts.csv", index=False)
    df_4tzk.to_csv(table_dir / "inha_4tzk_pocket_contacts.csv", index=False)

    rmsd_all, n_all = calc_rmsd_between(res_4qxm, res_4tzk)
    rmsd_loop, n_loop = calc_rmsd_between(res_4qxm, res_4tzk, subset_range=(196, 219))

    imp_df = pd.read_csv(table_dir / "physchem_permutation_importance.csv")
    make_figure3(df_4qxm, df_4tzk, imp_df, lig_4qxm, lig_4tzk, fig_path)

    shared = sorted(set(df_4qxm["res_label"]) & set(df_4tzk["res_label"]))
    n_hydro_4qxm = int((df_4qxm["chemical_class"] == "Hydrophobic").sum())
    hbonds_4qxm = df_4qxm[df_4qxm["putative_hbond"]]["res_label"].tolist()

    print("=== 3D Binding Pocket Analysis Summary ===")
    print(f"4QXM (GSK direct inhibitor): ligand={lig_4qxm} ({n_atoms_4qxm} heavy atoms), contacts <= {args.cutoff}A: {len(df_4qxm)}")
    print(f"  Hydrophobic contacts: {n_hydro_4qxm}/{len(df_4qxm)} | Putative H-bond anchors (<=3.5A): {hbonds_4qxm}")
    print(f"4TZK (1.62 A direct inhibitor): ligand={lig_4tzk} ({n_atoms_4tzk} heavy atoms), contacts <= {args.cutoff}A: {len(df_4tzk)}")
    print(f"Shared pocket residues between 4QXM and 4TZK: {len(shared)} -> {shared}")
    print(f"4QXM vs 4TZK C-alpha RMSD (all {n_all} res): {rmsd_all:.3f} A | Substrate-binding loop (196-219, {n_loop} res): {rmsd_loop:.3f} A")
    print(f"\nSaved:\n  - {table_dir / 'inha_4qxm_pocket_contacts.csv'}\n  - {table_dir / 'inha_4tzk_pocket_contacts.csv'}\n  - {fig_path}")


if __name__ == "__main__":
    main()
