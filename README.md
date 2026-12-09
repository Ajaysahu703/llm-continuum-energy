# Reproduction package

Context-aware software-level decision optimisation for energy-efficient and carbon-aware large language model inference across the edge, fog and cloud continuum (A. Sahu and N. Upadhayaya).

## Environment
Python 3.13; `pip install -r requirements.txt`. CPU only (4 cores, 15 GB RAM used). Seeds 1–5 are set in the run scripts.

## Data (downloaded by the scripts, not redistributed)
- Azure LLM inference traces 2023/2024 — https://github.com/Azure/AzurePublicDataset (CC BY 4.0)
- BurstGPT — https://github.com/HPMLL/BurstGPT (CC BY 4.0)
- ML.ENERGY leaderboard data — https://github.com/ml-energy/leaderboard (no licence file: analysed in place, not included here)
- Energy-Languages — https://github.com/greensoftwarelab/Energy-Languages (not included here)
- Our World in Data energy data — https://github.com/owid/energy-data (CC BY 4.0)
File hashes, versions and access dates: `logs/Data_Provenance_Log.csv`.

## Run order
1. `s4_data_calibration/01_provenance.py` … `05_dryrun.py` — download, hash, clean traces, calibrate the energy model (writes `calibration_report.json`), CPU micro-benchmark.
2. `s5_simulation/prep5.py`, `run5.py <cache> <runs> <s4 results> <procs> [group]`, then `analyse5.py` — 760 simulations, statistics and Figs 4–7.
3. `s6_comparison/compare6.py`, `analyse6.py` — reproduced published methods (Table 1, block B).
4. `diagrams/` — Figs 1–3 (`fig1_2.py`, `fig3_6.py`, merged by `merge_figs.py`) and Supplementary Fig. S1.
5. `s3_checks/s3_sympy_checks.py` — 19 symbolic/numerical checks of the equations.
6. `s7_s8_manuscript_build/`, `s9_assembly/` — reference numbering checks and document assembly.

## Contents
- `results/` — derived per-run results and summaries (no raw third-party data).
- `logs/` — Data Provenance Log and Reference Verification Log.
- `figures/` — vector PDFs of all main and supplementary figures.
- Energy-ledger schema: per run, per hour and tier — requests, dynamic energy, idle energy (J), operational dynamic, operational idle and embodied carbon (g), SLO count, quality sum, deferred requests and carbon saved (see `s5_simulation/sim5.py`, `acc` dictionary).

All energy values produced by this code are modelled or simulated; no hardware energy was measured.

Licence: MIT (see LICENSE). Archive: https://doi.org/10.5281/zenodo.25000343.
