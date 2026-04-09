"""
Community Microgrid Energy System Model — Case C
==================================================
MSc EGS Individual Coursework

This script implements and compares two dispatch policies for a community
microgrid with shared PV, shared battery, three loads, and grid connection:

  Policy 1 — Rule-based self-consumption (greedy, no price awareness)
  Policy 2 — Linear programming cost minimisation (perfect foresight)

It also runs a no-battery baseline for reference, performs systematic
verification checks, and computes the fairness allocation extension.

Author: [Name]
Date:   April 2026
"""

import pandas as pd
import numpy as np
from scipy.optimize import linprog
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. PARAMETERS
# ============================================================
E_CAP    = 10.0      # Battery usable capacity [kWh]
P_MAX    = 5.0       # Max charge / discharge power [kW]
ETA_RT   = 0.90      # Round-trip efficiency
ETA_CH   = np.sqrt(ETA_RT)   # Charge efficiency ≈ 0.9487
ETA_DIS  = np.sqrt(ETA_RT)   # Discharge efficiency ≈ 0.9487
SOC_INIT = 0.5 * E_CAP       # Initial SOC = 5 kWh
SOC_MIN  = 0.0       # Minimum SOC [kWh]
SOC_MAX  = E_CAP     # Maximum SOC [kWh]
DT       = 1.0       # Timestep [h]

print("=" * 65)
print("COMMUNITY MICROGRID MODEL — CASE C")
print("=" * 65)
print(f"\nBattery parameters:")
print(f"  Capacity:       {E_CAP} kWh")
print(f"  Max power:      {P_MAX} kW (charge and discharge)")
print(f"  Round-trip eff:  {ETA_RT*100:.0f}%  (η_ch = η_dis = {ETA_CH:.4f})")
print(f"  Initial SOC:    {SOC_INIT} kWh ({SOC_INIT/E_CAP*100:.0f}%)")
print(f"  Timestep:       {DT} h")

# ============================================================
# 2. DATA LOADING
# ============================================================
import os
DATA_FILE = os.path.join(os.path.dirname(__file__), 'caseC_community_microgrid_hourly.csv')
df = pd.read_csv(DATA_FILE)
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['total_load_kw'] = df['load1_kw'] + df['load2_kw'] + df['load3_kw']

T = len(df)
pv       = df['pv_kw'].values
load1    = df['load1_kw'].values
load2    = df['load2_kw'].values
load3    = df['load3_kw'].values
load_tot = df['total_load_kw'].values
pi_imp   = df['import_tariff_gbp_per_kwh'].values
pi_exp   = df['export_price_gbp_per_kwh'].values

print(f"\nDataset: {T} timesteps, {T*DT/24:.0f} days")
print(f"  Total PV:   {pv.sum()*DT:.1f} kWh")
print(f"  Total load: {load_tot.sum()*DT:.1f} kWh")
print(f"  PV/Load:    {pv.sum()/load_tot.sum()*100:.1f}%")

# ============================================================
# 3. NO-BATTERY BASELINE
# ============================================================
def run_no_battery(pv, load_tot, pi_imp, pi_exp):
    """Baseline: no battery. PV serves load, surplus exported, deficit imported."""
    T = len(pv)
    results = pd.DataFrame({
        'pv': pv, 'load': load_tot, 'pi_imp': pi_imp, 'pi_exp': pi_exp
    })
    net = load_tot - pv
    results['p_imp'] = np.maximum(net, 0)
    results['p_exp'] = np.maximum(-net, 0)
    results['cost'] = (results['p_imp'] * pi_imp - results['p_exp'] * pi_exp) * DT
    return results

baseline = run_no_battery(pv, load_tot, pi_imp, pi_exp)
print(f"\n--- NO-BATTERY BASELINE ---")
print(f"  Grid import:  {baseline['p_imp'].sum()*DT:.1f} kWh")
print(f"  Grid export:  {baseline['p_exp'].sum()*DT:.1f} kWh")
print(f"  Total cost:   £{baseline['cost'].sum():.2f}")

# ============================================================
# 4. POLICY 1: RULE-BASED SELF-CONSUMPTION
# ============================================================
def run_self_consumption(pv, load_tot, pi_imp, pi_exp,
                         e_cap=E_CAP, p_max=P_MAX,
                         eta_ch=ETA_CH, eta_dis=ETA_DIS,
                         soc_init=SOC_INIT, enforce_end_soc=True):
    """
    Greedy self-consumption dispatch (no price awareness):
      1. PV serves load directly.
      2. Surplus PV charges battery (up to limits).
      3. Remaining surplus is exported.
      4. Deficit is met by battery discharge first.
      5. Remaining deficit is imported from grid.
    """
    T = len(pv)
    soc   = np.zeros(T + 1)
    p_ch  = np.zeros(T)
    p_dis = np.zeros(T)
    p_imp = np.zeros(T)
    p_exp = np.zeros(T)
    soc[0] = soc_init

    for t in range(T):
        net = load_tot[t] - pv[t]  # positive = deficit, negative = surplus

        if net <= 0:
            # Surplus PV available
            surplus = -net
            # Charge battery with surplus
            charge_room = (e_cap - soc[t]) / eta_ch  # max power that can add energy
            charge_power = min(surplus, p_max, charge_room / DT)
            # Ensure non-negative (charge_room could be ~0)
            charge_power = max(charge_power, 0)
            p_ch[t] = charge_power
            remaining_surplus = surplus - charge_power
            p_exp[t] = remaining_surplus
            p_imp[t] = 0
            p_dis[t] = 0
        else:
            # Deficit — need more power than PV provides
            deficit = net
            # Discharge battery to cover deficit
            discharge_room = soc[t] * eta_dis  # max energy deliverable
            discharge_power = min(deficit, p_max, discharge_room / DT)
            discharge_power = max(discharge_power, 0)
            p_dis[t] = discharge_power
            remaining_deficit = deficit - discharge_power
            p_imp[t] = remaining_deficit
            p_ch[t] = 0
            p_exp[t] = 0

        # Update SOC
        soc[t + 1] = soc[t] + eta_ch * p_ch[t] * DT - p_dis[t] * DT / eta_dis

        # Safety clamp (should not be needed if logic is correct)
        soc[t + 1] = np.clip(soc[t + 1], SOC_MIN, SOC_MAX)

    cost = (p_imp * pi_imp - p_exp * pi_exp) * DT

    results = pd.DataFrame({
        'pv': pv, 'load': load_tot,
        'p_ch': p_ch, 'p_dis': p_dis,
        'p_imp': p_imp, 'p_exp': p_exp,
        'soc': soc[1:],  # SOC at end of each timestep
        'cost': cost,
        'pi_imp': pi_imp, 'pi_exp': pi_exp
    })
    results['soc_start'] = soc[:-1]
    return results

sc = run_self_consumption(pv, load_tot, pi_imp, pi_exp)
print(f"\n--- POLICY 1: SELF-CONSUMPTION ---")
print(f"  Grid import:    {sc['p_imp'].sum()*DT:.1f} kWh")
print(f"  Grid export:    {sc['p_exp'].sum()*DT:.1f} kWh")
print(f"  Battery cycles: {sc['p_ch'].sum()*DT/E_CAP:.1f}")
print(f"  Final SOC:      {sc['soc'].iloc[-1]:.2f} kWh")
print(f"  Total cost:     £{sc['cost'].sum():.2f}")
print(f"  Saving vs base: £{baseline['cost'].sum() - sc['cost'].sum():.2f} "
      f"({(1 - sc['cost'].sum()/baseline['cost'].sum())*100:.1f}%)")

# ============================================================
# 5. POLICY 2: LP COST OPTIMISATION
# ============================================================
def run_lp_optimisation(pv, load_tot, pi_imp, pi_exp,
                        e_cap=E_CAP, p_max=P_MAX,
                        eta_ch=ETA_CH, eta_dis=ETA_DIS,
                        soc_init=SOC_INIT, enforce_end_soc=True):
    """
    Minimise total community electricity cost using linear programming.

    Decision variables (per timestep t):
        x = [p_ch(0), ..., p_ch(T-1),
             p_dis(0), ..., p_dis(T-1),
             p_imp(0), ..., p_imp(T-1),
             p_exp(0), ..., p_exp(T-1)]

    Total variables: 4T

    Objective: min Σ_t [ π_imp(t)·p_imp(t)·Δt − π_exp(t)·p_exp(t)·Δt ]

    Constraints:
        1. Energy balance at each t:
           pv(t) + p_dis(t) + p_imp(t) = load(t) + p_ch(t) + p_exp(t)
        2. SOC dynamics (built into inequality via cumulative sums):
           SOC(t) = SOC_init + Σ_{s=0}^{t-1} [η_ch·p_ch(s) - p_dis(s)/η_dis]·Δt
           0 ≤ SOC(t) ≤ E_cap  for all t = 1,...,T
        3. End-of-horizon: SOC(T) ≥ SOC_init
        4. Bounds: 0 ≤ p_ch ≤ P_max, 0 ≤ p_dis ≤ P_max, p_imp ≥ 0, p_exp ≥ 0
    """
    T_ = len(pv)
    n_vars = 4 * T_

    # Variable indices
    idx_ch  = slice(0, T_)
    idx_dis = slice(T_, 2*T_)
    idx_imp = slice(2*T_, 3*T_)
    idx_exp = slice(3*T_, 4*T_)

    # --- Objective: min Σ [π_imp·p_imp - π_exp·p_exp] * Δt ---
    c = np.zeros(n_vars)
    c[idx_imp] = pi_imp * DT     # cost of importing
    c[idx_exp] = -pi_exp * DT    # revenue from exporting

    # --- Equality constraints: energy balance ---
    # pv(t) + p_dis(t) + p_imp(t) = load(t) + p_ch(t) + p_exp(t)
    # Rearranged: -p_ch(t) + p_dis(t) + p_imp(t) - p_exp(t) = load(t) - pv(t)
    A_eq = np.zeros((T_, n_vars))
    for t in range(T_):
        A_eq[t, t]          = -1   # p_ch
        A_eq[t, T_ + t]     =  1   # p_dis
        A_eq[t, 2*T_ + t]   =  1   # p_imp
        A_eq[t, 3*T_ + t]   = -1   # p_exp
    b_eq = load_tot[:T_] - pv[:T_]

    # --- Inequality constraints: SOC bounds ---
    # SOC(t) = SOC_init + Σ_{s=0}^{t-1} [η_ch·p_ch(s) - p_dis(s)/η_dis]·Δt
    # For SOC upper bound: SOC(t) ≤ E_cap
    #   Σ [η_ch·p_ch(s) - p_dis(s)/η_dis]·Δt ≤ E_cap - SOC_init
    # For SOC lower bound: SOC(t) ≥ 0
    #   Σ [-η_ch·p_ch(s) + p_dis(s)/η_dis]·Δt ≤ SOC_init

    # We need 2T inequality constraints (upper + lower for each t=1..T)
    n_ineq = 2 * T_
    if enforce_end_soc:
        n_ineq += 1  # extra constraint for end SOC

    A_ub = np.zeros((n_ineq, n_vars))
    b_ub = np.zeros(n_ineq)

    for t in range(1, T_ + 1):
        # SOC(t) ≤ E_cap  →  cumulative charge contribution ≤ E_cap - SOC_init
        row_upper = t - 1
        for s in range(t):
            A_ub[row_upper, s]      =  eta_ch * DT    # p_ch contribution
            A_ub[row_upper, T_ + s] = -DT / eta_dis    # p_dis contribution
        b_ub[row_upper] = e_cap - soc_init

        # SOC(t) ≥ 0  →  -cumulative ≤ SOC_init
        row_lower = T_ + t - 1
        for s in range(t):
            A_ub[row_lower, s]      = -eta_ch * DT
            A_ub[row_lower, T_ + s] =  DT / eta_dis
        b_ub[row_lower] = soc_init

    # End-of-horizon: SOC(T) ≥ SOC_init
    # -Σ [η_ch·p_ch(s) - p_dis(s)/η_dis]·Δt ≤ 0  (i.e., net storage ≥ 0)
    if enforce_end_soc:
        row_end = 2 * T_
        for s in range(T_):
            A_ub[row_end, s]      = -eta_ch * DT
            A_ub[row_end, T_ + s] =  DT / eta_dis
        b_ub[row_end] = 0.0  # SOC(T) ≥ SOC_init → net change ≥ 0

    # --- Variable bounds ---
    bounds = []
    for t in range(T_):
        bounds.append((0, p_max))   # p_ch
    for t in range(T_):
        bounds.append((0, p_max))   # p_dis
    for t in range(T_):
        bounds.append((0, None))    # p_imp (no upper bound)
    for t in range(T_):
        bounds.append((0, None))    # p_exp

    # --- Solve ---
    print("  Solving LP... ", end="", flush=True)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method='highs')
    print(f"Status: {res.message}")

    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")

    # Extract solution
    x = res.x
    p_ch  = x[idx_ch]
    p_dis = x[idx_dis]
    p_imp = x[idx_imp]
    p_exp = x[idx_exp]

    # Reconstruct SOC
    soc = np.zeros(T_ + 1)
    soc[0] = soc_init
    for t in range(T_):
        soc[t+1] = soc[t] + eta_ch * p_ch[t] * DT - p_dis[t] * DT / eta_dis

    cost = (p_imp * pi_imp - p_exp * pi_exp) * DT

    results = pd.DataFrame({
        'pv': pv[:T_], 'load': load_tot[:T_],
        'p_ch': p_ch, 'p_dis': p_dis,
        'p_imp': p_imp, 'p_exp': p_exp,
        'soc': soc[1:],
        'cost': cost,
        'pi_imp': pi_imp[:T_], 'pi_exp': pi_exp[:T_]
    })
    results['soc_start'] = soc[:-1]
    return results

print(f"\n--- POLICY 2: LP COST OPTIMISATION ---")
lp = run_lp_optimisation(pv, load_tot, pi_imp, pi_exp)
print(f"  Grid import:    {lp['p_imp'].sum()*DT:.1f} kWh")
print(f"  Grid export:    {lp['p_exp'].sum()*DT:.1f} kWh")
print(f"  Battery cycles: {lp['p_ch'].sum()*DT/E_CAP:.1f}")
print(f"  Final SOC:      {lp['soc'].iloc[-1]:.2f} kWh")
print(f"  Total cost:     £{lp['cost'].sum():.2f}")
print(f"  Saving vs base: £{baseline['cost'].sum() - lp['cost'].sum():.2f} "
      f"({(1 - lp['cost'].sum()/baseline['cost'].sum())*100:.1f}%)")
print(f"  Saving vs SC:   £{sc['cost'].sum() - lp['cost'].sum():.2f}")

# ============================================================
# 6. VERIFICATION SUITE
# ============================================================
print("\n" + "=" * 65)
print("VERIFICATION CHECKS")
print("=" * 65)

def verify_policy(name, res):
    """Run all verification checks on a policy result."""
    print(f"\n--- Verifying: {name} ---")
    passed = 0
    total = 0

    # CHECK 1: Energy balance at every timestep
    total += 1
    lhs = res['pv'] + res['p_dis'] + res['p_imp']
    rhs = res['load'] + res['p_ch'] + res['p_exp']
    balance_err = np.abs(lhs - rhs)
    max_err = balance_err.max()
    print(f"  [1] Energy balance (bus):  max |error| = {max_err:.2e}  ", end="")
    if max_err < 1e-8:
        print("✓ PASS")
        passed += 1
    else:
        print(f"✗ FAIL (at t={balance_err.argmax()})")

    # CHECK 2: SOC bounds
    total += 1
    soc_vals = res['soc'].values
    soc_min_actual = soc_vals.min()
    soc_max_actual = soc_vals.max()
    print(f"  [2] SOC bounds [{SOC_MIN}, {SOC_MAX}]: "
          f"actual [{soc_min_actual:.4f}, {soc_max_actual:.4f}]  ", end="")
    if soc_min_actual >= SOC_MIN - 1e-8 and soc_max_actual <= SOC_MAX + 1e-8:
        print("✓ PASS")
        passed += 1
    else:
        print("✗ FAIL")

    # CHECK 3: Power bounds
    total += 1
    ch_ok = (res['p_ch'].min() >= -1e-8) and (res['p_ch'].max() <= P_MAX + 1e-8)
    dis_ok = (res['p_dis'].min() >= -1e-8) and (res['p_dis'].max() <= P_MAX + 1e-8)
    imp_ok = res['p_imp'].min() >= -1e-8
    exp_ok = res['p_exp'].min() >= -1e-8
    all_power_ok = ch_ok and dis_ok and imp_ok and exp_ok
    print(f"  [3] Power bounds:         ch=[{res['p_ch'].min():.4f},{res['p_ch'].max():.4f}] "
          f"dis=[{res['p_dis'].min():.4f},{res['p_dis'].max():.4f}]  ", end="")
    if all_power_ok:
        print("✓ PASS")
        passed += 1
    else:
        print("✗ FAIL")

    # CHECK 4: SOC dynamics consistency
    total += 1
    soc_full = np.concatenate([[res['soc_start'].iloc[0]], res['soc'].values])
    soc_reconstructed = np.zeros(T + 1)
    soc_reconstructed[0] = SOC_INIT
    for t in range(T):
        soc_reconstructed[t+1] = soc_reconstructed[t] + \
            ETA_CH * res['p_ch'].iloc[t] * DT - \
            res['p_dis'].iloc[t] * DT / ETA_DIS
    soc_dyn_err = np.abs(soc_full - soc_reconstructed).max()
    print(f"  [4] SOC dynamics:         max |error| = {soc_dyn_err:.2e}  ", end="")
    if soc_dyn_err < 1e-6:
        print("✓ PASS")
        passed += 1
    else:
        print("✗ FAIL")

    # CHECK 5: Cumulative energy audit
    total += 1
    E_in = (res['pv'].sum() + res['p_imp'].sum()) * DT
    E_out = (res['load'].sum() + res['p_exp'].sum()) * DT
    E_stored = res['soc'].iloc[-1] - SOC_INIT
    # Battery losses
    E_loss = (ETA_CH * res['p_ch'].sum() - res['p_ch'].sum() * ETA_CH) * DT  # this is 0 by definition
    # Actual loss = energy into battery - energy out of battery - net stored
    E_batt_in = ETA_CH * res['p_ch'].sum() * DT
    E_batt_out = res['p_dis'].sum() * DT / ETA_DIS
    # Wait, let me reconsider. Energy accounting:
    # Energy entering system: PV + grid import
    # Energy leaving system: loads + grid export
    # Energy stored: ΔE_battery = SOC_final - SOC_initial
    # Losses: battery round-trip losses
    # Balance: E_in = E_out + ΔE_stored + E_losses
    delta_soc = res['soc'].iloc[-1] - SOC_INIT
    batt_charge_energy = res['p_ch'].sum() * DT       # energy drawn from bus to charge
    batt_stored = ETA_CH * res['p_ch'].sum() * DT     # energy actually stored
    batt_discharge_energy = res['p_dis'].sum() * DT / ETA_DIS  # energy delivered to bus (wait no...)

    # Let me be precise:
    # From bus perspective:
    #   Into bus: PV + p_dis + p_imp  (energy balance already checked)
    #   Out of bus: load + p_ch + p_exp
    # From battery perspective:
    #   Energy added to battery: η_ch * p_ch * Δt
    #   Energy removed from battery: p_dis * Δt / η_dis
    #   Net = η_ch * Σp_ch*Δt - Σp_dis*Δt / η_dis = ΔSOC
    # System-level:
    #   Total in from external = PV + p_imp (generation + grid)
    #   Total out to external = load + p_exp (consumption + grid)
    #   Difference = ΔSOC + losses
    E_external_in = (res['pv'].sum() + res['p_imp'].sum()) * DT
    E_external_out = (res['load'].sum() + res['p_exp'].sum()) * DT
    E_losses = (1 - ETA_CH) * res['p_ch'].sum() * DT + \
               (1 - ETA_DIS) / ETA_DIS * res['p_dis'].sum() * DT
    # Actually: energy drawn from bus for charging = p_ch*Δt
    #           energy stored = η_ch * p_ch * Δt → loss = (1-η_ch)*p_ch*Δt
    #           energy drawn from storage = p_dis*Δt/η_dis
    #           energy delivered to bus = p_dis*Δt → but wait, p_dis IS the bus-side power
    # Let me re-derive from the SOC equation:
    #   SOC(t+1) = SOC(t) + η_ch*p_ch*Δt - p_dis*Δt/η_dis
    # So from the battery's internal perspective:
    #   Energy stored in = η_ch * p_ch * Δt (only fraction η_ch of bus draw enters)
    #   Energy removed = p_dis * Δt / η_dis (must remove more than bus gets)
    # Wait, that's not right either. Let me think again.
    #
    # Convention in the brief (standard):
    #   p_ch = power flowing INTO battery from bus
    #   p_dis = power flowing FROM battery to bus
    #   SOC(t+1) = SOC(t) + η_ch * p_ch(t) * Δt - p_dis(t) / η_dis * Δt
    #
    # This means:
    #   - When charging: bus gives p_ch kW, battery stores η_ch * p_ch kW worth
    #   - When discharging: battery gives p_dis kW to bus, internal drain is p_dis/η_dis
    #
    # Energy balance:
    #   charge loss = (1 - η_ch) * p_ch * Δt  (heat during charge)
    #   discharge loss = (1/η_dis - 1) * p_dis * Δt  (heat during discharge)
    #   total loss = Σ [(1-η_ch)*p_ch + (1/η_dis - 1)*p_dis] * Δt
    #
    #   E_in_external - E_out_external = ΔSOC + total_loss
    #   where ΔSOC = SOC_final - SOC_initial
    #
    # BUT the bus-side energy balance (already verified in Check 1) gives:
    #   PV + p_dis + p_imp = load + p_ch + p_exp  (at each t)
    # Summing: Σ(PV + p_imp) = Σ(load + p_exp) + Σ(p_ch - p_dis)
    # So: E_external_in - E_external_out = Σ(p_ch - p_dis)*Δt
    # And: ΔSOC = Σ(η_ch*p_ch - p_dis/η_dis)*Δt
    #
    # The bus-side net battery flow: Σ(p_ch - p_dis)*Δt
    # The internal net:              Σ(η_ch*p_ch - p_dis/η_dis)*Δt = ΔSOC
    # Difference = losses = Σ[(1-η_ch)*p_ch + (1/η_dis-1)*p_dis]*Δt
    #
    # So: E_external_in - E_external_out = ΔSOC + losses ✓

    net_bus_battery = (res['p_ch'].sum() - res['p_dis'].sum()) * DT
    audit_lhs = E_external_in - E_external_out
    audit_rhs = net_bus_battery  # from bus perspective
    audit_err = abs(audit_lhs - audit_rhs)

    # Also verify the decomposition
    charge_loss = (1 - ETA_CH) * res['p_ch'].sum() * DT
    discharge_loss = (1/ETA_DIS - 1) * res['p_dis'].sum() * DT
    total_loss = charge_loss + discharge_loss
    decomp_check = abs(net_bus_battery - delta_soc - total_loss)

    print(f"  [5] Cumulative energy audit:")
    print(f"       E_in - E_out = {audit_lhs:.4f} kWh,  Σ(p_ch-p_dis)·Δt = {audit_rhs:.4f} kWh  "
          f"err = {audit_err:.2e}  ", end="")
    if audit_err < 1e-6:
        print("✓ PASS")
        passed += 1
    else:
        print("✗ FAIL")

    print(f"       ΔSOC = {delta_soc:.4f}, losses = {total_loss:.4f}, "
          f"sum = {delta_soc + total_loss:.4f}  err = {decomp_check:.2e}  ", end="")
    if decomp_check < 1e-6:
        print("✓ (decomposition consistent)")
    else:
        print("✗ (decomposition inconsistent)")

    # CHECK 6: End-of-horizon SOC
    total += 1
    final_soc = res['soc'].iloc[-1]
    print(f"  [6] End-of-horizon SOC:   {final_soc:.4f} ≥ {SOC_INIT}?  ", end="")
    if final_soc >= SOC_INIT - 1e-6:
        print("✓ PASS")
        passed += 1
    else:
        print(f"✗ FAIL (shortfall = {SOC_INIT - final_soc:.4f} kWh)")

    # CHECK 7: No simultaneous charge/discharge
    total += 1
    simul = ((res['p_ch'] > 1e-6) & (res['p_dis'] > 1e-6)).sum()
    print(f"  [7] No simultaneous ch/dis: {simul} violations  ", end="")
    if simul == 0:
        print("✓ PASS")
        passed += 1
    else:
        print(f"✗ FAIL")

    # CHECK 8: Unit consistency — manual check on one timestep
    total += 1
    t_check = 50  # pick a mid-day timestep
    print(f"  [8] Unit spot-check at t={t_check}:")
    print(f"       PV={res['pv'].iloc[t_check]:.3f} kW + "
          f"p_dis={res['p_dis'].iloc[t_check]:.3f} kW + "
          f"p_imp={res['p_imp'].iloc[t_check]:.3f} kW")
    print(f"       = load={res['load'].iloc[t_check]:.3f} kW + "
          f"p_ch={res['p_ch'].iloc[t_check]:.3f} kW + "
          f"p_exp={res['p_exp'].iloc[t_check]:.3f} kW")
    lhs_check = res['pv'].iloc[t_check] + res['p_dis'].iloc[t_check] + res['p_imp'].iloc[t_check]
    rhs_check = res['load'].iloc[t_check] + res['p_ch'].iloc[t_check] + res['p_exp'].iloc[t_check]
    print(f"       LHS = {lhs_check:.6f}, RHS = {rhs_check:.6f}, "
          f"cost = {pi_imp[t_check]:.4f} £/kWh × {res['p_imp'].iloc[t_check]:.3f} kW × {DT} h "
          f"= £{pi_imp[t_check]*res['p_imp'].iloc[t_check]*DT:.4f}")
    spot_err = abs(lhs_check - rhs_check)
    if spot_err < 1e-8:
        print(f"       ✓ PASS")
        passed += 1
    else:
        print(f"       ✗ FAIL")

    print(f"  TOTAL: {passed}/{total} checks passed")
    return passed == total

v1 = verify_policy("Self-Consumption", sc)
v2 = verify_policy("LP Optimisation", lp)

# ============================================================
# 7. COMPARISON SUMMARY
# ============================================================
print("\n" + "=" * 65)
print("COMPARISON SUMMARY")
print("=" * 65)
print(f"{'Metric':<30} {'No Battery':>12} {'Self-Cons':>12} {'LP Optimal':>12}")
print("-" * 66)
print(f"{'Total cost (£)':<30} {baseline['cost'].sum():>12.2f} {sc['cost'].sum():>12.2f} {lp['cost'].sum():>12.2f}")
print(f"{'Grid import (kWh)':<30} {baseline['p_imp'].sum()*DT:>12.1f} {sc['p_imp'].sum()*DT:>12.1f} {lp['p_imp'].sum()*DT:>12.1f}")
print(f"{'Grid export (kWh)':<30} {baseline['p_exp'].sum()*DT:>12.1f} {sc['p_exp'].sum()*DT:>12.1f} {lp['p_exp'].sum()*DT:>12.1f}")
print(f"{'Self-consumption rate (%)':<30} {'N/A':>12} {(1-sc['p_exp'].sum()/pv.sum())*100:>11.1f}% {(1-lp['p_exp'].sum()/pv.sum())*100:>11.1f}%")
print(f"{'Saving vs no-battery (£)':<30} {'—':>12} {baseline['cost'].sum()-sc['cost'].sum():>12.2f} {baseline['cost'].sum()-lp['cost'].sum():>12.2f}")
print(f"{'Saving vs no-battery (%)':<30} {'—':>12} {(1-sc['cost'].sum()/baseline['cost'].sum())*100:>11.1f}% {(1-lp['cost'].sum()/baseline['cost'].sum())*100:>11.1f}%")

# ============================================================
# 8. FAIRNESS EXTENSION — COST ALLOCATION
# ============================================================
print("\n" + "=" * 65)
print("EXTENSION: FAIRNESS & COST ALLOCATION")
print("=" * 65)

# Step 1: Compute each household's standalone cost (no battery, no sharing)
loads = {'Load 1': load1, 'Load 2': load2, 'Load 3': load3}
load_fractions = {}
standalone_costs = {}

for name, load_arr in loads.items():
    frac = load_arr.sum() / load_tot.sum()
    load_fractions[name] = frac
    # Each household's share of PV (proportional to load)
    pv_share = pv * frac
    net_load = load_arr - pv_share
    imp = np.maximum(net_load, 0)
    exp = np.maximum(-net_load, 0)
    cost = (imp * pi_imp - exp * pi_exp).sum() * DT
    standalone_costs[name] = cost

total_standalone = sum(standalone_costs.values())
community_cost_lp = lp['cost'].sum()
total_saving = total_standalone - community_cost_lp

print("\nStandalone costs (proportional PV share, no battery, no sharing):")
for name in loads:
    print(f"  {name}: £{standalone_costs[name]:.2f}  "
          f"(load fraction: {load_fractions[name]*100:.1f}%)")
print(f"  Sum of standalone: £{total_standalone:.2f}")
print(f"  Community LP cost: £{community_cost_lp:.2f}")
print(f"  Total saving:      £{total_saving:.2f}")

# Method 1: Proportional allocation (by standalone cost)
print("\nMethod 1 — Proportional allocation:")
for name in loads:
    share = standalone_costs[name] / total_standalone
    allocated_cost = community_cost_lp * share
    saving = standalone_costs[name] - allocated_cost
    print(f"  {name}: allocated £{allocated_cost:.2f}  "
          f"(saving: £{saving:.2f}, {saving/standalone_costs[name]*100:.1f}%)")

# Method 2: Shapley value
# For 3 players, need to evaluate cost for all 2^3 - 1 = 7 coalitions
print("\nMethod 2 — Shapley value allocation:")

def coalition_cost(members, pv, loads_dict, pi_imp, pi_exp):
    """
    Compute the optimal cost for a coalition of households sharing PV and battery.
    Members is a list of load names.
    PV is shared proportionally among all 3 houses, but only coalition members use it.
    For simplicity, each coalition member gets their proportional share of PV.
    The coalition runs the LP optimisation on their aggregate load and PV share.
    """
    total_load_all = sum(l.sum() for l in loads_dict.values())
    coalition_load = sum(loads_dict[m] for m in members)
    # Coalition's share of PV based on their load fraction
    coalition_pv_frac = sum(loads_dict[m].sum() for m in members) / total_load_all
    coalition_pv = pv * coalition_pv_frac

    # If single household, no battery (standalone)
    # If coalition, they share the battery
    if len(members) == 1:
        net_l = coalition_load - coalition_pv
        imp = np.maximum(net_l, 0)
        exp = np.maximum(-net_l, 0)
        return (imp * pi_imp - exp * pi_exp).sum() * DT
    else:
        # Run LP for this coalition with shared battery
        res = run_lp_optimisation(coalition_pv, coalition_load, pi_imp, pi_exp)
        return res['cost'].sum()

import itertools
players = ['Load 1', 'Load 2', 'Load 3']

# Compute cost for every coalition
coalition_costs = {}
for r in range(1, len(players) + 1):
    for combo in itertools.combinations(players, r):
        key = frozenset(combo)
        coalition_costs[key] = coalition_cost(
            list(combo), pv, loads, pi_imp, pi_exp)
        if len(combo) <= 2:
            print(f"  v({set(combo)}) = £{coalition_costs[key]:.2f}")

grand_coalition_cost = coalition_costs[frozenset(players)]
print(f"  v({{all}}) = £{grand_coalition_cost:.2f}")

# Compute Shapley values
shapley = {}
n = len(players)
for i in players:
    phi = 0
    others = [p for p in players if p != i]
    for r in range(0, len(others) + 1):
        for combo in itertools.combinations(others, r):
            S = frozenset(combo)
            S_with_i = S | {i}
            import math
            weight = math.factorial(len(S)) * math.factorial(n - len(S) - 1) / math.factorial(n)
            marginal = coalition_costs[S_with_i] - (coalition_costs[S] if len(S) > 0 else 0)
            phi += weight * marginal
    shapley[i] = phi

print("\nShapley value allocation:")
for name in players:
    saving = standalone_costs[name] - shapley[name]
    print(f"  {name}: allocated £{shapley[name]:.2f}  "
          f"(saving: £{saving:.2f}, {saving/standalone_costs[name]*100:.1f}%)")
print(f"  Sum of Shapley values: £{sum(shapley.values()):.2f}  "
      f"(grand coalition: £{grand_coalition_cost:.2f})")
print(f"  Budget balance error: £{abs(sum(shapley.values()) - grand_coalition_cost):.4f}")

# ============================================================
# 9. SAVE ALL RESULTS
# ============================================================
# Merge timestamps into results
for res_df in [sc, lp]:
    res_df['timestamp'] = df['timestamp'].values
    res_df['load1'] = load1
    res_df['load2'] = load2
    res_df['load3'] = load3

OUT_DIR = os.path.dirname(__file__)
sc.to_csv(os.path.join(OUT_DIR, 'results_self_consumption.csv'), index=False)
lp.to_csv(os.path.join(OUT_DIR, 'results_lp_optimal.csv'), index=False)
baseline.to_csv(os.path.join(OUT_DIR, 'results_baseline.csv'), index=False)

print("\n✓ Results saved to CSV files.")
print("Now generating visualisations...")
