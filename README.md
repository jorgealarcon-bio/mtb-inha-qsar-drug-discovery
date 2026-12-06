# Computational Drug Discovery & QSAR Modeling Against *Mycobacterium tuberculosis* InhA

A reproducible computer-aided drug discovery (CADD) and Quantitative Structure-Activity Relationship (QSAR) pipeline targeting **Enoyl-[acyl-carrier-protein] reductase (InhA, UniProt `P9WGR1`, ChEMBL `CHEMBL1849`)** of *Mycobacterium tuberculosis*.

## Therapeutic Rationale
First-line tuberculosis drug **isoniazid (INH)** is a prodrug that requires activation by the bacterial catalase-peroxidase **KatG** before inhibiting **InhA** (an essential enzyme in mycolic acid cell-wall biosynthesis). Because the majority of clinical isoniazid resistance in multidrug-resistant tuberculosis (MDR-TB) arises from **KatG loss-of-function mutations**, developing **direct InhA inhibitors** that bypass KatG activation is a major preclinical drug discovery strategy against antimicrobial resistance (AMR).

## Planned Workflow
1. **ChEMBL Bioactivity Curation (`src/fetch_chembl_inha.py`)** — Programmatic retrieval of *M. tuberculosis* InhA (`CHEMBL1849`) $IC_{50}$ records via the ChEMBL REST API, salt stripping, SMILES standardization, duplicate aggregation, and $pIC_{50}$ conversion.
2. **Cheminformatics & Developability Profiling (`src/featurize_and_profile.py`)** — Calculation of Lipinski Rule-of-5 descriptors, TPSA, QED (*druglikeness*), PAINS structural alerts, and Morgan (ECFP4) fingerprints using `RDKit`.
3. **Scaffold-Split QSAR Modeling (`src/train_qsar_models.py`)** — Benchmarking interpretable machine learning models (`scikit-learn`) under strict **Bemis-Murcko scaffold splitting** to evaluate generalization to novel chemical series, with applicability domain and feature-importance interpretation.
4. **3D Binding-Pocket Structural Analysis (`src/analyze_binding_pocket.py`)** — Structural inspection of direct InhA inhibitor complexes from the PDB (`4QXM`, `4TZK`) to link QSAR chemical drivers with active-site interactions.

## Repository Structure
```text
mtb-inha-qsar-drug-discovery/
├── data/
│   ├── raw/            # Raw ChEMBL JSON/CSV exports and PDB structures
│   └── processed/      # Curated pIC50 dataset and RDKit descriptor tables
├── src/                # Modular, CLI-runnable Python pipeline scripts
├── results/
│   ├── tables/         # Evaluation metrics, model benchmarks, top candidates
│   └── figures/        # High-resolution (300 DPI) plots
├── environment.yml     # Minimal reproducible Mamba/Conda environment
└── README.md
```

## Environment Setup
```bash
mamba env create -f environment.yml
mamba activate cadd-inha
```

*(Project in active development — results, metrics, and figures will be updated as each pipeline stage completes.)*
