# Computational Drug Discovery & Scaffold-Split QSAR Against *Mycobacterium tuberculosis* InhA

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-0f766e.svg)](https://www.rdkit.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-f59e0b.svg)](https://scikit-learn.org/)
[![ChEMBL](https://img.shields.io/badge/Data-ChEMBL%20CHEMBL1849-7c3aed.svg)](https://www.ebi.ac.uk/chembl/)

An end-to-end, reproducible Computer-Aided Drug Discovery (CADD) pipeline combining **ChEMBL bioactivity curation**, **RDKit cheminformatics & developability profiling**, **Bemis-Murcko scaffold-split QSAR modeling**, and **3D active-site structural analysis** against **Enoyl-[acyl-carrier-protein] reductase (InhA, UniProt `P9WGR1`, ChEMBL `CHEMBL1849`)** of *Mycobacterium tuberculosis*.

---

## 1. Therapeutic Rationale (Overcoming MDR-TB Resistance)

**InhA** is an essential NADH-dependent enoyl-ACP reductase in the FAS-II pathway required for *M. tuberculosis* mycolic acid cell-wall biosynthesis. The first-line antitubercular drug **isoniazid (INH)** is a prodrug that requires metabolic activation by the mycobacterial catalase-peroxidase **KatG** to form a covalent INH-NAD adduct inhibiting InhA.

Because **70–80% of clinical isoniazid resistance in multidrug-resistant tuberculosis (MDR-TB)** stems from **KatG loss-of-function mutations** rather than mutations in InhA itself, discovering **direct InhA inhibitors** that bind the enzyme without KatG activation is a central preclinical strategy against antimicrobial resistance (AMR).

---

## 2. Pipeline Architecture & Curation Audit

All steps are modular, deterministic, and executed via CLI scripts in `src/`:

```text
ChEMBL REST API (CHEMBL1849, 488 raw IC50 records)
        │
        ▼  src/fetch_chembl_inha.py
Strict MedChem Curation (nM, exact '=', RDKit salt-strip & uncharge, InChIKey dedup)
        │  → 339 unique standardized compounds (pIC50: 3.40–8.70; 39.8% Active ≥ 6.0)
        ▼  src/featurize_and_profile.py
RDKit Profiling (Lipinski Ro5, Veber, QED, PAINS, LE/LLE, 144 Bemis-Murcko scaffolds)
        │
        ▼  src/train_qsar_models.py
Scaffold-Split 5-Fold QSAR (ECFP4 + PhysChem; Regression + VS Classification + Y-Rand + AD)
        │
        ▼  src/analyze_binding_pocket.py
3D Structure–QSAR Link (PDB 4QXM GSK direct inhibitor & 4TZK 1.62 Å crystal complexes)
```

### Data Curation Attrition Trail (`results/tables/curation_attrition_log.csv`)

| Curation Step | Records | Unique Molecules | Rule Applied |
| :--- | :---: | :---: | :--- |
| 1. Raw ChEMBL `IC50` | 488 | 430 | All `IC50` rows retrieved for `CHEMBL1849` |
| 2. Valid SMILES & `nM` | 456 | 398 | Non-null SMILES, `IC50 > 0`, standardized `nM` units |
| 3. Exact `=` Relation | 402 | 345 | Excluded 52 right-censored (`>`/`>=`) rows from regression |
| 4. Validity & Flagged Dups | 364 | 342 | Removed 38 validity-commented / `potential_duplicate` rows |
| 5. RDKit Standardization | 364 | 341 | Largest organic fragment (salt strip), neutralized, `InChIKey` |
| **6. Final Curated Set** | **339** | **339** | Median `pIC50` per `InChIKey`; dropped 2 replicate conflicts (`range > 1.5`) |

---

## 3. Chemical Space & Medicinal Chemistry Profiling

![Chemical Space and Druglikeness](results/figures/fig1_chemspace_and_druglikeness.png)

### Key Cheminformatics Findings
- **High Structural Diversity:** **144 unique Bemis-Murcko scaffolds** across 339 compounds, enabling strict scaffold-level generalization testing.
- **Oral Druglikeness vs. PAINS Risk:** While **97.6%** (331/339) pass Lipinski's Rule of 5 ($\le 1$ violation) and **95.3%** pass Veber oral criteria, **16.5% (56/339)** trigger **PAINS structural alerts** (promiscuous assay-interference substructures), highlighting why automated structural-alert filtering is essential before hit prioritization.
- **Potency Is Driven by Specific Polarity & 3D Shape, Not Non-Specific Lipophilicity:** Mann-Whitney U testing (`results/tables/active_vs_inactive_stats.csv`) shows **no significant difference in `LogP`** between Actives (`3.86`) and Inactives (`3.92`, $p = 0.172$). Instead, potent inhibitors ($pIC_{50} \ge 6.0$) exhibit significantly higher **`TPSA`** (`99.5` vs `54.9 Å²`, $p = 1.31 \times 10^{-11}$), **`HBD`** (`2` vs `1`, $p = 1.75 \times 10^{-14}$), **`MolWt`** (`441.4` vs `356.4 Da`, $p = 6.68 \times 10^{-15}$), and **`FractionCSP3`** (`0.333` vs `0.235`, $p = 3.63 \times 10^{-4}$).
- **Classic Potency vs. QED Trade-Off:** Because active inhibitors are larger and more flexible (`RotBonds`: `7` vs `4`), median **`QED`** decreases (`0.480` vs `0.665`), illustrating the real-world medicinal chemistry balance between potency and oral developability.

### Top Prioritized Lead-Like InhA Inhibitors (PAINS-Free, Lipinski & Veber Compliant, Ranked by LLE)

| ChEMBL ID | $pIC_{50}$ | Median $IC_{50}$ (nM) | MW (Da) | LogP | TPSA ($\text{Å}^2$) | QED | LE | **LLE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CHEMBL3125276`** | 8.30 | 5.0 | 481.5 | 1.03 | 135.8 | 0.48 | 0.325 | **7.27** |
| **`CHEMBL3125104`** | 8.52 | 3.0 | 467.5 | 1.33 | 129.7 | 0.46 | 0.343 | **7.19** |
| **`CHEMBL3125266`** | 8.52 | 3.0 | 495.5 | 1.51 | 135.8 | 0.45 | 0.324 | **7.01** |
| **`CHEMBL3125279`** | 7.92 | 12.0 | 409.5 | 1.23 | 123.5 | **0.66** | 0.362 | **6.69** |
| **`CHEMBL3125270`** | 8.40 | 4.0 | 423.5 | 1.71 | 123.5 | **0.62** | **0.371** | **6.69** |

*(Full Top 15 table in `results/tables/top15_lead_candidates_inha.csv`. Notably, `CHEMBL3125270` combines 4 nM potency, LE = 0.371, LLE = 6.69, and QED = 0.625 with zero Lipinski/PAINS flags.)*

---

## 4. Scaffold-Split QSAR Modeling & Applicability Domain

To avoid the optimistic leakage of random splitting across congeneric series, all models were benchmarked under both **5-Fold Random CV** and strict **5-Fold Bemis-Murcko Scaffold CV (`GroupKFold` / `StratifiedGroupKFold`)**, alongside **Y-randomization** (OECD QSAR validation) and **Applicability Domain (AD)** quantification.

![QSAR Benchmark and Applicability Domain](results/figures/fig2_qsar_benchmark_and_ad.png)

### Model Benchmark Summary (`results/tables/qsar_model_benchmark.csv`)

#### Continuous Potency Regression ($pIC_{50}$)
| Model | Random 5-Fold $R^2$ | Random RMSE | **Scaffold 5-Fold $R^2$** | **Scaffold RMSE** | **Scaffold Spearman $\rho$** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ridge (`ECFP4+Desc`) | 0.567 | 0.778 | 0.433 | 0.890 | 0.563 |
| RF (`PhysChem Only`) | 0.570 | 0.775 | 0.440 | 0.884 | 0.626 |
| **RF (`ECFP4+Desc`)** | **0.706** | **0.641** | **0.610** | **0.738** | **0.737** |
| ExtraTrees (`ECFP4+Desc`) | 0.722 | 0.623 | 0.609 | 0.739 | 0.716 |
| SVR-RBF (`ECFP4+Desc`) | 0.686 | 0.662 | 0.488 | 0.846 | 0.605 |
| *Y-Randomization Control (5×)* | — | — | **-0.054** | — | — |

#### Virtual Screening Classification (Active $pIC_{50} \ge 6.0$ vs. Inactive)
| Model | Random ROC-AUC | **Scaffold ROC-AUC** | **Scaffold PR-AUC** | **Balanced Acc.** | **EF10%** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LogReg (`ECFP4+Desc`) | 0.883 | 0.855 | 0.812 | 0.781 | 2.36× |
| RF (`PhysChem Only`) | 0.901 | 0.850 | 0.800 | 0.767 | 2.36× |
| **RF (`ECFP4+Desc`)** | **0.921** | **0.903** | **0.880** | **0.825** | **2.51×** |
| ExtraTrees (`ECFP4+Desc`) | 0.922 | 0.889 | 0.871 | 0.801 | 2.51× |
| SVC-RBF (`ECFP4+Desc`) | 0.893 | 0.818 | 0.777 | 0.761 | 2.22× |
| *Y-Randomization Control (5×)* | — | **0.504** | — | — | — |

### Key Modeling Takeaways
- **Strong Scaffold Generalization:** `RF (ECFP4+Desc)` retains **$R^2 = 0.610$**, **Spearman $\rho = 0.737$**, and **ROC-AUC = `0.903`** on completely unseen scaffolds, achieving the **theoretical maximum Top-10% Enrichment Factor (`2.51×`, 100% active hit rate in the top decile)**.
- **2D Substructures Matter:** Adding `ECFP4` circular fingerprints to physicochemical descriptors boosts scaffold-split $R^2$ by **+0.170** (`0.440 → 0.610`) and ROC-AUC by **+0.053** (`0.850 → 0.903`).
- **Applicability Domain & Activity Cliffs:** Predictions inside the Applicability Domain (max ECFP4 Tanimoto to training fold $\ge 0.40$, $n=280$) achieve **median absolute error = `0.39` log units (MAE `0.53`)** vs. **`0.60` (MAE `0.71`)** outside the AD ($n=59$). In the closest analog bin ($\ge 0.70$), median error is lowest (`~0.25`), while a small subset of **activity cliffs** ($|\Delta pIC_{50}| > 2.0$) illustrates the known sensitivity ceiling of 2D fingerprint QSAR.

---

## 5. 3D Binding-Pocket Structural Link (`4QXM` & `4TZK`)

To connect our 2D QSAR feature drivers to physical active-site chemistry, we analyzed two crystal complexes of *M. tuberculosis* InhA bound to direct inhibitors: **`4QXM`** (2.20 Å, bound to GSK direct inhibitor `713` / `GSK_SB713`) and **`4TZK`** (1.62 Å, bound to pyrrolidine carboxamide `641`).

![3D Binding Pocket Linked to QSAR](results/figures/fig3_inha_3d_pocket_link.png)

- **Conserved Direct-Inhibitor Binding Architecture:** `4QXM` and `4TZK` superpose with **0.632 Å Cα RMSD** (268 residues; **0.601 Å** across the substrate-binding loop `196–219`) and share **11 conserved active-site contacts** ($\le 4.5\text{ Å}$): **`NAD+` cofactor**, `Gly96`, `Phe97`, `Met98`, `Met103`, `Phe149`, **`Tyr158`**, `Met161`, `Met199`, `Ile202`, and `Leu207`.
- **Physical Explanation of QSAR Permutation Drivers:**
  1. **`TPSA` (`+0.100`) & `NumHeteroatoms` (`+0.052`):** Required to form direct hydrogen-bond anchors with the **`NAD+` ribose/cofactor (`2.71 Å`)** and the **`Met98` backbone (`2.79 Å`)**, while engaging the catalytic **`Tyr158`** pocket (`3.89 Å`).
  2. **`RotBonds` (`+0.169`) & `LogP` (`+0.060`):** Allow direct inhibitors to span and pack into the elongated **hydrophobic fatty-acyl substrate channel** (12/17 contacts in `4QXM`: `Phe149`, `Phe97`, `Met103`, `Met161`, `Met199`, `Ile202`, `Leu207`).

---

## 6. Limitations & Practical Next Steps (*In Silico* vs. Preclinical)

1. **Enzymatic $IC_{50}$ ≠ Whole-Cell Mycobacterial Activity (`MIC`):** *M. tuberculosis* possesses a thick, lipid-rich mycolic acid cell envelope and active efflux pumps. Compounds with single-digit nanomolar biochemical InhA $IC_{50}$ can still lose potency in whole-cell `MIC` assays if permeability is poor; integrating paired `MIC` and permeability models is the natural next step.
2. **2D Fingerprint Ceiling on Activity Cliffs:** 2D ECFP4 descriptors cannot fully resolve subtle 3D stereochemical clashes or induced-fit movements of the InhA substrate-binding loop; structure-based docking or 3D pharmacophore rescoring should be layered onto the top QSAR virtual-screening hits.
3. **Experimental ADMET Confirmation:** Computed Lipinski/Veber/QED/PAINS filters reduce attrition risk early, but microsomal stability, cytotoxicity, and hERG liability require experimental validation.

---

## 7. Reproducibility

```bash
# 1. Create and activate minimal Mamba environment
mamba env create -f environment.yml
mamba activate cadd-inha

# 2. Run the full reproducible pipeline from scratch
python src/fetch_chembl_inha.py
python src/featurize_and_profile.py
python src/train_qsar_models.py
python src/analyze_binding_pocket.py
```

### Repository Structure
```text
mtb-inha-qsar-drug-discovery/
├── data/
│   ├── raw/            # Raw ChEMBL IC50 dump (CHEMBL1849) and PDB crystals (4QXM, 4TZK)
│   └── processed/      # Curated pIC50 dataset and RDKit descriptor tables
├── src/
│   ├── fetch_chembl_inha.py
│   ├── featurize_and_profile.py
│   ├── train_qsar_models.py
│   └── analyze_binding_pocket.py
├── results/
│   ├── tables/         # Attrition log, Mann-Whitney stats, Top 15 leads, QSAR benchmarks, 3D contacts
│   └── figures/        # High-resolution (300 DPI) Figs 1–3
├── environment.yml
└── README.md
```
