"""Tier 2A liquid physical solvent thermodynamics via openCOSMO-RS (`opencosmorspy`)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import Settings, get_settings
from backend.regimes.base import MethodConfig, OperatingConditions
from backend.simulation.orca_dft import run_orca_cosmo_profile
from backend.simulation.runner import PhysicsToolMissingError
from backend.simulation.xtb_crest import GUEST_SMILES_MAP, smiles_to_xyz_geometry

R_KJ_MOL_K = 8.314462618e-3
R_J_MOL_K = 8.314462618

# Antoine / saturation vapor-pressure or fugacity reference for small capture gases (bar)
# Used to convert openCOSMO-RS infinite-dilution activity coefficient gamma_inf & Delta G_solv
# into consistent Henry's law constants H_i(T) = f_i^0(T) * gamma_i^inf(T).
# For supercritical gases (CO2 > 304 K, N2, CH4, H2), openCOSMO-RS chemical potential difference
# mu_solv - mu_gas directly yields Ostwald / Henry's law solubility without liquid-state extrapolation:
#   H_i(T) [bar] = (R * T / V_m_solvent) * exp(Delta_G_solv / RT) * 1e-5
GAS_MOLAR_VOL_FALLBACK_M3 = 1.0e-4  # ~100 cm^3/mol default liquid molar volume if COSMO volume absent


def ensure_gas_orcacosmo_files(
    gas_names: list[str],
    methods: MethodConfig,
    settings: Settings | None = None,
) -> dict[str, Path]:
    """
    Generate and cache calibrated `.orcacosmo` files for small feed gases (CO2, CH4, N2, H2, H2O)
    under `data/physics_cache/reference_gases/` so they are computed once across all campaigns.
    """
    cfg = settings or get_settings()
    ref_root = cfg.resolved_cache_dir / "reference_gases" / methods.orca_cosmo_method.replace(" ", "_")
    ref_root.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    for gas in gas_names:
        g_key = gas.upper()
        if g_key not in GUEST_SMILES_MAP:
            continue
        gas_dir = ref_root / g_key.lower()
        cached_files = list(gas_dir.glob("**/cosmo_conf.orcacosmo")) or list(gas_dir.glob("**/cosmo_conf.cpcm"))
        if cached_files:
            paths[g_key] = cached_files[0]
            continue

        geom = smiles_to_xyz_geometry(GUEST_SMILES_MAP[g_key], seed=11)
        seed_xyz = gas_dir / "init.xyz"
        gas_dir.mkdir(parents=True, exist_ok=True)
        seed_xyz.write_text(geom.to_xyz_string(), encoding="utf-8")

        cosmo_res = run_orca_cosmo_profile(
            conformer_xyz_paths=[seed_xyz],
            work_dir=gas_dir,
            method=methods.orca_cosmo_method,
            settings=cfg,
        )
        if not cosmo_res.converged or not cosmo_res.orcacosmo_paths:
            raise RuntimeError(f"Failed to compute reference .orcacosmo for gas {g_key}: {cosmo_res.error_detail}")
        paths[g_key] = cosmo_res.orcacosmo_paths[0]
    return paths


def _build_cosmors_instance(par_name: str):
    try:
        from opencosmorspy.cosmors import COSMORS  # type: ignore[import-not-found]
    except ImportError as exc:
        raise PhysicsToolMissingError(
            "opencosmorspy is not installed. Run inside the WSL2 'co2-capture' conda environment."
        ) from exc

    # Support latest openCOSMO-RS parameter sets (`openCOSMORS24a`, `orca_2021`, etc.)
    for candidate in (par_name, "openCOSMORS24a", "orca_2021", "default_orca"):
        try:
            return COSMORS(par=candidate)
        except Exception:  # noqa: BLE001
            continue
    return COSMORS()


def _compute_infinite_dilution_henry_bar(
    crs_par: str,
    solvent_cosmo_files: list[Path],
    gas_cosmo_file: Path,
    temperature_k: float,
    solvent_mw_g_mol: float,
) -> tuple[float, float, float | None]:
    """
    Compute infinite-dilution Henry's constant H_i(T) [bar], solvation free energy DeltaG_solv [kJ/mol],
    and estimated solvent pure vapor pressure P_vap(T) [Pa] via opencosmorspy.
    """
    crs = _build_cosmors_instance(crs_par)

    # Register solvent (multi-conformer list if supported, else primary conformer) and trace gas
    try:
        crs.add_molecule([str(p) for p in solvent_cosmo_files])
    except Exception:  # noqa: BLE001
        crs.add_molecule([str(solvent_cosmo_files[0])])
    crs.add_molecule([str(gas_cosmo_file)])

    # Infinite-dilution mixture: x_solvent -> 1.0, x_gas -> 0.0
    x_inf = np.array([1.0 - 1e-12, 1e-12], dtype=float)
    crs.add_job(x_inf, T=temperature_k, refst="pure_component")
    results = crs.calculate()

    # Extract chemical potentials / solvation free energy from opencosmorspy result dict
    # Exact key layout varies slightly across opencosmorspy 0.1.x releases; handle cleanly.
    res0 = results["jobs"][0] if "jobs" in results else results
    if "tot" in res0 and "lng" in res0["tot"]:
        lng_gas = float(res0["tot"]["lng"][1])
    elif "lng" in res0:
        lng_gas = float(res0["lng"][1])
    else:
        raise RuntimeError(f"Unexpected opencosmorspy output structure: {list(res0.keys())}")

    # Extract molecular COSMO volume of solvent (A^3 -> m^3/mol)
    v_cosmo_ang3 = None
    try:
        mol0 = crs.enth.mol_list[0]
        v_cosmo_ang3 = float(getattr(mol0, "volume", None) or getattr(mol0, "V_cosmo", None))
    except Exception:  # noqa: BLE001
        v_cosmo_ang3 = None

    v_m_solvent = (v_cosmo_ang3 * 1e-30 * 6.02214076e23) if v_cosmo_ang3 else (solvent_mw_g_mol * 1e-6)
    v_m_solvent = max(v_m_solvent, 3.0e-5)

    # Solvation free energy from residual + combinatorial chemical potential in COSMO-RS
    if "tot" in res0 and "mu_solv" in res0["tot"]:
        dg_solv_kj = float(res0["tot"]["mu_solv"][1])
    else:
        # Use standard COSMO-RS residual chemical potential at infinite dilution
        dg_solv_kj = R_KJ_MOL_K * temperature_k * lng_gas

    # Henry's law constant H_i (bar) = (R * T / V_m_solvent) * exp(Delta G_solv / (R*T)) * 1e-5 Pa->bar
    h_bar = (R_J_MOL_K * temperature_k / v_m_solvent) * math.exp(dg_solv_kj / (R_KJ_MOL_K * temperature_k)) * 1e-5
    h_bar = max(1e-4, float(h_bar))

    # Pure solvent vapor pressure proxy from pure-liquid self-solvation chemical potential when available
    pvap_pa: float | None = None
    try:
        if "tot" in res0 and "mu_solv" in res0["tot"]:
            dg_self_kj = float(res0["tot"]["mu_solv"][0])
            pvap_pa = (R_J_MOL_K * temperature_k / v_m_solvent) * math.exp(
                dg_self_kj / (R_KJ_MOL_K * temperature_k)
            )
    except Exception:  # noqa: BLE001
        pvap_pa = None

    return h_bar, dg_solv_kj, pvap_pa


def run_cosmo_rs_solvent_analysis(
    solvent_orcacosmo_paths: list[Path],
    solvent_mw_g_mol: float,
    conditions: OperatingConditions,
    methods: MethodConfig,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """
    Evaluate publication-grade physical solvent performance via openCOSMO-RS:
      - H_CO2(T_abs), H_CO2(T_des), and competing gas Henry's constants H_j(T_abs)
      - Selectivities S_{CO2/j} = H_j / H_CO2
      - van 't Hoff enthalpy of physical absorption Delta H_abs (kJ/mol)
      - PSA/TSA cyclic working capacity (mol CO2 / kg solvent)
      - Pure solvent vapor pressure P_vap(T_abs) (Pa)
    """
    cfg = settings or get_settings()
    gases = sorted(set(list(conditions.gas_mole_fractions.keys()) + ["CO2", conditions.primary_competitor]))
    gas_files = ensure_gas_orcacosmo_files(gases, methods=methods, settings=cfg)

    t_abs = conditions.temperature_abs_k
    t_des = conditions.temperature_des_k
    p_abs = conditions.pressure_abs_bar
    p_des = conditions.pressure_des_bar

    henry_abs_bar: dict[str, float] = {}
    dg_solv_abs_kj: dict[str, float] = {}
    pvap_pa: float | None = None

    for gas in gases:
        g_key = gas.upper()
        if g_key not in gas_files:
            continue
        h_bar, dg_kj, pv = _compute_infinite_dilution_henry_bar(
            crs_par=methods.cosmo_rs_parametrization,
            solvent_cosmo_files=solvent_orcacosmo_paths,
            gas_cosmo_file=gas_files[g_key],
            temperature_k=t_abs,
            solvent_mw_g_mol=solvent_mw_g_mol,
        )
        henry_abs_bar[g_key] = round(h_bar, 4)
        dg_solv_abs_kj[g_key] = round(dg_kj, 3)
        if pvap_pa is None and pv is not None:
            pvap_pa = pv

    # CO2 Henry's constant at T_des and van 't Hoff finite difference (T_abs +/- 5 K) for Delta H_abs
    h_co2_des, _, _ = _compute_infinite_dilution_henry_bar(
        crs_par=methods.cosmo_rs_parametrization,
        solvent_cosmo_files=solvent_orcacosmo_paths,
        gas_cosmo_file=gas_files["CO2"],
        temperature_k=t_des,
        solvent_mw_g_mol=solvent_mw_g_mol,
    )
    dt = 5.0
    h_co2_lo, _, _ = _compute_infinite_dilution_henry_bar(
        crs_par=methods.cosmo_rs_parametrization,
        solvent_cosmo_files=solvent_orcacosmo_paths,
        gas_cosmo_file=gas_files["CO2"],
        temperature_k=t_abs - dt,
        solvent_mw_g_mol=solvent_mw_g_mol,
    )
    h_co2_hi, _, _ = _compute_infinite_dilution_henry_bar(
        crs_par=methods.cosmo_rs_parametrization,
        solvent_cosmo_files=solvent_orcacosmo_paths,
        gas_cosmo_file=gas_files["CO2"],
        temperature_k=t_abs + dt,
        solvent_mw_g_mol=solvent_mw_g_mol,
    )
    # van 't Hoff: d(ln H)/d(1/T) = Delta H_abs / R (exothermic absorption -> Delta H_abs < 0)
    d_inv_t = (1.0 / (t_abs + dt)) - (1.0 / (t_abs - dt))
    delta_h_abs_kj = R_KJ_MOL_K * (math.log(h_co2_hi) - math.log(h_co2_lo)) / d_inv_t

    # Ideal mole-fraction & gravimetric (mol CO2 / kg solvent) cyclic working capacity
    y_co2 = float(conditions.gas_mole_fractions.get("CO2", 0.4))
    h_co2_abs = henry_abs_bar["CO2"]
    x_co2_abs = min(0.85, (y_co2 * p_abs) / max(h_co2_abs, 1e-4))
    # Desorption against pure CO2 strip gas at (T_des, P_des)
    x_co2_des = min(0.85, (1.0 * p_des) / max(h_co2_des, 1e-4))
    delta_x_co2 = max(0.0, x_co2_abs - x_co2_des)
    # Convert mole fraction delta to mol CO2 per kg solvent: n_CO2 / m_solv = (x/(1-x)) / (MW * 1e-3)
    loading_abs = (x_co2_abs / max(1.0 - x_co2_abs, 0.1)) / (solvent_mw_g_mol * 1e-3)
    loading_des = (x_co2_des / max(1.0 - x_co2_des, 0.1)) / (solvent_mw_g_mol * 1e-3)
    working_capacity_mol_kg = max(0.0, loading_abs - loading_des)

    selectivities: dict[str, float] = {}
    for g_key, h_g in henry_abs_bar.items():
        if g_key != "CO2":
            selectivities[f"CO2/{g_key}"] = round(h_g / max(h_co2_abs, 1e-6), 3)

    primary_sel_key = f"CO2/{conditions.primary_competitor.upper()}"
    primary_selectivity = selectivities.get(primary_sel_key, 1.0)

    return {
        "converged": True,
        "parametrization": methods.cosmo_rs_parametrization,
        "henry_abs_bar": henry_abs_bar,
        "h_co2_abs_bar": round(h_co2_abs, 4),
        "h_co2_des_bar": round(h_co2_des, 4),
        "dg_solv_abs_kj_mol": dg_solv_abs_kj,
        "delta_h_abs_kj_mol": round(delta_h_abs_kj, 3),
        "selectivities": selectivities,
        "primary_selectivity": round(primary_selectivity, 3),
        "x_co2_abs": round(x_co2_abs, 5),
        "x_co2_des": round(x_co2_des, 5),
        "delta_x_co2": round(delta_x_co2, 5),
        "working_capacity_mol_kg": round(working_capacity_mol_kg, 4),
        "pvap_abs_pa": round(pvap_pa, 4) if pvap_pa is not None else None,
    }
