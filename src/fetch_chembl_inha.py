#!/usr/bin/env python3
"""
Step 1: Programmatic ChEMBL Bioactivity Retrieval & Medicinal Chemistry Curation.

Downloads IC50 bioactivity records for Mycobacterium tuberculosis InhA
(ChEMBL target CHEMBL1849, UniProt P9WGR1) from the ChEMBL REST API, performs
RDKit structure standardization (salt stripping, neutralization, canonical SMILES,
InChIKey), deduplicates replicates by median pIC50, and logs a transparent
curation attrition audit trail.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")


def fetch_chembl_ic50(target_id: str) -> pd.DataFrame:
    """Fetch all IC50 activity records for a ChEMBL target via REST API."""
    records = []
    offset = 0
    limit = 500
    while True:
        url = (
            f"https://www.ebi.ac.uk/chembl/api/data/activity.json"
            f"?target_chembl_id={target_id}&standard_type=IC50"
            f"&limit={limit}&offset={offset}"
        )
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        acts = payload.get("activities", [])
        if not acts:
            break
        for a in acts:
            records.append(
                {
                    "activity_id": a.get("activity_id"),
                    "molecule_chembl_id": a.get("molecule_chembl_id"),
                    "canonical_smiles": a.get("canonical_smiles"),
                    "standard_type": a.get("standard_type"),
                    "standard_relation": a.get("standard_relation"),
                    "standard_value": a.get("standard_value"),
                    "standard_units": a.get("standard_units"),
                    "pchembl_value": a.get("pchembl_value"),
                    "assay_chembl_id": a.get("assay_chembl_id"),
                    "assay_type": a.get("assay_type"),
                    "assay_description": a.get("assay_description"),
                    "document_chembl_id": a.get("document_chembl_id"),
                    "document_year": a.get("document_year"),
                    "data_validity_comment": a.get("data_validity_comment"),
                    "potential_duplicate": a.get("potential_duplicate"),
                }
            )
        offset += len(acts)
        if offset >= payload["page_meta"]["total_count"]:
            break
    return pd.DataFrame(records)


def standardize_smiles(smiles: str) -> tuple[str | None, str | None, bool]:
    """
    Standardize a SMILES string using RDKit:
    - Parse SMILES
    - Strip salts/counterions (LargestFragmentChooser)
    - Neutralize formal charges (Uncharger)
    - Return (parent_canonical_smiles, inchikey, had_salt_stripped)
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None, False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, False

    had_salt = "." in smiles
    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()

    parent = lfc.choose(mol)
    parent = uncharger.uncharge(parent)
    if parent is None or parent.GetNumAtoms() < 3:
        return None, None, had_salt

    # Require organic carbon-containing small molecule
    if not any(atom.GetAtomicNum() == 6 for atom in parent.GetAtoms()):
        return None, None, had_salt

    canon_smi = Chem.MolToSmiles(parent, canonical=True)
    inchikey = Chem.MolToInchiKey(parent)
    return canon_smi, inchikey, had_salt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch and curate M. tuberculosis InhA IC50 data from ChEMBL."
    )
    parser.add_argument("--target", default="CHEMBL1849", help="ChEMBL target ID.")
    parser.add_argument(
        "--active-threshold",
        type=float,
        default=6.0,
        help="pIC50 threshold defining Active (default: 6.0 -> IC50 <= 1 uM).",
    )
    parser.add_argument(
        "--max-replicate-range",
        type=float,
        default=1.5,
        help="Drop compounds whose replicate pIC50 range exceeds this value.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    table_dir = root / "results" / "tables"
    for d in (raw_dir, proc_dir, table_dir):
        d.mkdir(parents=True, exist_ok=True)

    attrition: list[dict] = []

    def log_step(step_name: str, df_cur: pd.DataFrame, note: str = "") -> None:
        n_rows = len(df_cur)
        n_mols = (
            df_cur["inchikey"].nunique()
            if "inchikey" in df_cur.columns
            else df_cur["molecule_chembl_id"].nunique()
        )
        attrition.append(
            {
                "step": step_name,
                "n_records": int(n_rows),
                "n_unique_molecules": int(n_mols),
                "notes": note,
            }
        )
        print(f"  [{step_name}] rows={n_rows}, unique_mols={n_mols} {note}")

    print(f"Fetching IC50 records from ChEMBL for {args.target}...")
    raw_df = fetch_chembl_ic50(args.target)
    raw_path = raw_dir / f"chembl_{args.target}_ic50_raw.csv"
    raw_df.to_csv(raw_path, index=False)
    print(f"Saved raw dataset: {raw_path} ({len(raw_df)} rows)\n")

    df = raw_df.copy()
    log_step("1_Raw_ChEMBL_IC50", df, "All IC50 records retrieved from API")

    # 2. Numeric standard_value, valid SMILES, nM units
    df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
    df = df[
        df["canonical_smiles"].notna()
        & df["standard_value"].notna()
        & (df["standard_value"] > 0)
        & (df["standard_units"] == "nM")
    ].copy()
    log_step("2_Valid_SMILES_and_nM", df, "Non-null SMILES, IC50 > 0, units == nM")

    # 3. Exact relation '=' only (avoid censored '>'/'<' biasing regression)
    censored_df = df[df["standard_relation"].isin([">", ">="])].copy()
    df = df[df["standard_relation"] == "="].copy()
    log_step(
        "3_Exact_Relation_Only",
        df,
        f"Exact '=' measurements only ({len(censored_df)} right-censored '>' rows separated)",
    )

    # 4. Drop ChEMBL validity-flagged anomalies and explicit duplicates
    valid_mask = df["data_validity_comment"].isna() & (
        df["potential_duplicate"].fillna(0).astype(int) == 0
    )
    n_flagged = int((~valid_mask).sum())
    df = df[valid_mask].copy()
    log_step(
        "4_Validity_and_No_Flagged_Dups",
        df,
        f"Removed {n_flagged} validity-commented or potential_duplicate rows",
    )

    # 5. RDKit molecular standardization (salt strip + uncharge + InChIKey)
    std_results = df["canonical_smiles"].apply(standardize_smiles)
    df["parent_smiles"] = [r[0] for r in std_results]
    df["inchikey"] = [r[1] for r in std_results]
    df["salt_stripped"] = [r[2] for r in std_results]
    n_salts = int(df["salt_stripped"].sum())
    df = df[df["parent_smiles"].notna() & df["inchikey"].notna()].copy()
    log_step(
        "5_RDKit_Standardized",
        df,
        f"Salt-stripped ({n_salts} salt rows), neutralized, organic parent molecules",
    )

    # 6. Compute pIC50 = 9 - log10(IC50_nM)
    df["pIC50"] = 9.0 - np.log10(df["standard_value"].astype(float))

    # 7. Deduplicate by parent InChIKey (median pIC50) & check replicate consistency
    agg = (
        df.groupby("inchikey", as_index=False)
        .agg(
            parent_smiles=("parent_smiles", "first"),
            molecule_chembl_id=("molecule_chembl_id", "first"),
            n_measurements=("pIC50", "count"),
            pIC50_median=("pIC50", "median"),
            pIC50_mean=("pIC50", "mean"),
            pIC50_min=("pIC50", "min"),
            pIC50_max=("pIC50", "max"),
            ic50_median_nM=("standard_value", "median"),
            n_assays=("assay_chembl_id", "nunique"),
            earliest_year=("document_year", "min"),
        )
    )
    agg["pIC50_range"] = agg["pIC50_max"] - agg["pIC50_min"]
    n_conflicts = int((agg["pIC50_range"] > args.max_replicate_range).sum())
    agg_clean = agg[agg["pIC50_range"] <= args.max_replicate_range].copy()

    # Rename pIC50_median to pIC50 as primary target
    agg_clean["pIC50"] = agg_clean["pIC50_median"].round(4)
    agg_clean["ic50_median_nM"] = agg_clean["ic50_median_nM"].round(2)
    agg_clean["pIC50_range"] = agg_clean["pIC50_range"].round(4)
    agg_clean["is_active"] = (agg_clean["pIC50"] >= args.active_threshold).astype(int)
    agg_clean["activity_class"] = np.where(
        agg_clean["is_active"] == 1, "Active (pIC50 >= 6)", "Inactive (pIC50 < 6)"
    )

    agg_clean = agg_clean.sort_values("pIC50", ascending=False).reset_index(drop=True)
    log_step(
        "6_Deduplicated_Consistent",
        agg_clean,
        f"Aggregated by InChIKey median pIC50; dropped {n_conflicts} replicate conflicts (range > {args.max_replicate_range})",
    )

    curated_path = proc_dir / "inha_ic50_curated.csv"
    agg_clean.to_csv(curated_path, index=False)

    attrition_df = pd.DataFrame(attrition)
    attrition_path = table_dir / "curation_attrition_log.csv"
    attrition_df.to_csv(attrition_path, index=False)

    n_active = int(agg_clean["is_active"].sum())
    n_inactive = int((agg_clean["is_active"] == 0).sum())
    print("\n--- Curated Dataset Summary ---")
    print(f"Curated file: {curated_path}")
    print(f"Unique standardized compounds: {len(agg_clean)}")
    print(
        f"pIC50 range: {agg_clean['pIC50'].min():.2f} to {agg_clean['pIC50'].max():.2f} "
        f"(median={agg_clean['pIC50'].median():.2f}, std={agg_clean['pIC50'].std():.2f})"
    )
    print(
        f"Class balance (threshold pIC50 >= {args.active_threshold}): "
        f"Active={n_active} ({100*n_active/len(agg_clean):.1f}%), "
        f"Inactive={n_inactive} ({100*n_inactive/len(agg_clean):.1f}%)"
    )


if __name__ == "__main__":
    main()
