# Autonomous Physical CO2 Capture Molecular Discovery Agent

A publication-grade, semi-autonomous AI molecular discovery system that iteratively proposes, simulates, diagnoses, and optimizes small organic molecules for **physical $\text{CO}_2$ capture**.

## Key Capabilities

- **Multi-Regime Pluggable Architecture**
  - **Host–Guest Molecular Binding (`host_guest`)**: Non-covalent $\text{Host}\cdots\text{CO}_2$ and competing-gas conformer search (`GFN2-xTB` + `CREST`), counterpoise BSSE-corrected DFT (`ORCA 6`), and energy decomposition analysis (`Psi4` SAPT0: electrostatics, exchange, induction, dispersion).
  - **Liquid Physical Solvents (`liquid_solvent`)**: Calibrated `ORCA 6` `.orcacosmo` $\sigma$-profiles $\rightarrow$ `openCOSMO-RS` infinite-dilution Henry's law constants, selectivity ($\text{CO}_2/\text{N}_2$, $\text{CO}_2/\text{CH}_4$, $\text{CO}_2/\text{H}_2$, $\text{H}_2\text{O}$ competition), vapor pressure $P_{\text{vap}}(T)$, and PSA/TSA working capacity, plus on-demand `OpenMM` + `OpenFF` + `Packmol` MD density, viscosity, and alchemical solvation free energy (FEP).
- **Multi-Fidelity Physics Funnel (Real Physics Only)**
  - **Tier 0**: RDKit valence/stability/SA guardrails, chemisorption motif exclusion (rejecting unhindered primary/secondary amines & reactive nucleophiles), and Joback/Marrero-Gani $T_m/T_b$ phase-window gating with uncertainty flags.
  - **Tier 1**: `GFN2-xTB` + `CREST` conformer/complex optimization with pre- vs. post-optimization bond-order/topology verification (automatically flagging covalent $\text{CO}_2$ adduct formation as unintended chemisorption) and a bounded retry ladder.
  - **Tier 2A**: `ORCA 6` DFT + `openCOSMO-RS` + `Psi4` SAPT0.
  - **Tier 2B**: Optional `OpenMM` MD & alchemical FEP for Pareto champions or user-promoted candidates.
- **Hybrid LLM + Quantitative Optimizer**
  - Provider-agnostic cloud LLM adapter (**Anthropic Claude**, **OpenAI**, **Google Gemini**) with episodic hypothesis tree and structured physics failure diagnostics.
  - Multi-objective Pareto front with physisorption $\Delta H$ sweet-spot windows, industrial baseline benchmarking (Selexol/DEPG, propylene carbonate, Sulfolane, NMP, methanol, DMC), and surrogate/Bayesian acquisition scoring.
- **Resumable Persistence, Steering & Publication Exports**
  - SQLite ledger + cross-campaign `(InChIKey, method_spec_hash, regime_config_hash)` physics cache + structured artifact store under `data/outputs/`.
  - React + Vite + TypeScript live dashboard (`3Dmol.js`, Pareto/SAPT0 plots, hypothesis tree, mid-run steering controls) + `co2-agent` CLI.
  - Exportable publication bundle (`protocol.yaml`, `candidates.csv`, `pareto_structures.sdf`, `.xyz` files, `report.md`, `report.tex`).

---

## Quickstart (Windows + WSL2 Ubuntu)

### 1. One-Time Prerequisites on Windows
1. Install WSL2 (Ubuntu) from an **Administrator PowerShell**:
   ```powershell
   wsl --install -d Ubuntu
   ```
   Reboot if prompted and create your Linux user account.
2. Register for a free academic account at the [ORCA Forum](https://orcaforum.kofo.mpg.de) and download the **ORCA 6.x Linux x86-64** `.tar.xz` archive (e.g., `orca_6_0_1_linux_x86-64_shared_openmpi416.tar.xz`).

### 2. Automated WSL2 Environment Setup
Open Ubuntu (WSL2), navigate to the repository (or clone it directly inside WSL2 `~/co2-capture-agent` for best I/O speed), and run:

```bash
bash scripts/setup_wsl_env.sh /mnt/c/Users/<YourUser>/Downloads/orca_6_*.tar.xz
```

This installs Miniforge, creates the `co2-capture` Python 3.11 Conda environment (`rdkit`, `xtb`, `crest`, `psi4`, `openmm`, `openff-toolkit`, `packmol`, `opencosmorspy`, `thermo`, FastAPI, CLI, LLM SDKs), extracts ORCA 6 into `~/software/orca`, and builds the React frontend.

### 3. Configure `.env` & Verify Physics Stack
```bash
cp .env.example .env
# Edit .env to set LLM_PROVIDER, LLM_MODEL, and your API key(s)
conda activate co2-capture
co2-agent doctor
python scripts/verify_physics_stack.py
```

### 4. Run the Dashboard & Campaigns
Start the FastAPI backend inside WSL2 (automatically forwarded to Windows `http://localhost:8000`):
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
For frontend development with hot reload:
```bash
cd frontend && npm run dev -- --host
```
Or launch and manage campaigns directly from the CLI:
```bash
co2-agent benchmark --regime liquid_solvent
co2-agent run --name "High-P Biogas Solvents" --regime liquid_solvent --preset pre_combustion_biogas --max-iterations 10
co2-agent steer <campaign_id> --guidance "Focus on cyclic sulfones and fluorinated glymes with low H2O affinity"
co2-agent export <campaign_id> --out exports/biogas_campaign
```
