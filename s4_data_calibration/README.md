# S4 harness (cloud workspace)
Run in order (Python 3.13, `pip install -r requirements.txt`; data are downloaded by the commands in the prompt, Section 2.4, into DATA):
1. `01_provenance.py DATA LOGS` – SHA-256 Data Provenance Log + workspace probe
2. `02_clean_traces.py DATA CLEAN LOGS` – clean Azure 2023/2024 and BurstGPT, temporal splits (days 1-4 train, 5 val, 6-7 test)
3. `03_calibrate.py DATA RESULTS` – decode energy-per-token model on ML.ENERGY (leave-family-out) and CPU time-to-energy check on Energy-Languages (leave-language-out)
4. `04_cpu_microbench.py RESULTS` – CPU mechanism check (prefill vs decode, batch, INT8); time is measured, nothing here is LLM-scale energy
5. `05_dryrun.py CODE CLEAN RESULTS` – one-day dry run of B0, B1, MILP oracle (SciPy/HiGHS) and the proposed policy
Modules: config.py (every parameter with provenance label), energy_model.py, predictor.py, simulator.py.
ML.ENERGY data have no licence: they are analysed in place and not included in this package.
