"""
Visualisation Script — Community Microgrid Case C
===================================================
Generates all figures for the report.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as ticker

# Style setup
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'figure.dpi': 200,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Colours
C_PV     = '#F4A300'   # amber/gold for solar
C_BATT   = '#2E86AB'   # blue for battery
C_GRID   = '#A23B72'   # magenta for grid
C_LOAD   = '#1B1B1E'   # near-black for load
C_L1     = '#2E86AB'
C_L2     = '#A23B72'
C_L3     = '#F18F01'
C_EXP    = '#C73E1D'   # red for export
C_IMP    = '#A23B72'
C_SC     = '#2E86AB'   # self-consumption policy
C_LP     = '#F18F01'   # LP policy
C_BASE   = '#999999'   # baseline

import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Load results
sc = pd.read_csv(os.path.join(SCRIPT_DIR, 'results_self_consumption.csv'))
lp = pd.read_csv(os.path.join(SCRIPT_DIR, 'results_lp_optimal.csv'))
baseline = pd.read_csv(os.path.join(SCRIPT_DIR, 'results_baseline.csv'))

for df_ in [sc, lp]:
    df_['timestamp'] = pd.to_datetime(df_['timestamp'])

df = pd.read_csv(os.path.join(SCRIPT_DIR, 'caseC_community_microgrid_hourly.csv'))
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['total_load_kw'] = df['load1_kw'] + df['load2_kw'] + df['load3_kw']

T = len(df)
DT = 1.0

OUT = os.path.join(SCRIPT_DIR, 'figures')
import os
os.makedirs(OUT, exist_ok=True)

# ============================================================
# FIGURE 1: Load profiles and PV generation (3 days)
# ============================================================
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

# Pick 3 representative days (days 3-5)
t_start, t_end = 48, 120  # hours 48-120
ts = df['timestamp'].iloc[t_start:t_end]

ax = axes[0]
ax.fill_between(ts, 0, df['load3_kw'].iloc[t_start:t_end], alpha=0.5, color=C_L3, label='Load 3')
ax.fill_between(ts, 0, df['load2_kw'].iloc[t_start:t_end], alpha=0.5, color=C_L2, label='Load 2')
ax.fill_between(ts, 0, df['load1_kw'].iloc[t_start:t_end], alpha=0.5, color=C_L1, label='Load 1')
ax.plot(ts, df['total_load_kw'].iloc[t_start:t_end], color=C_LOAD, linewidth=1.5, label='Total load')
ax.plot(ts, df['pv_kw'].iloc[t_start:t_end], color=C_PV, linewidth=2, label='PV generation')
ax.set_ylabel('Power (kW)')
ax.set_title('Community Load Profiles and PV Generation (3 representative days)')
ax.legend(loc='upper right', ncol=3)
ax.set_ylim(bottom=0)

ax2 = axes[1]
ax2.plot(ts, df['import_tariff_gbp_per_kwh'].iloc[t_start:t_end] * 100, color=C_IMP, linewidth=1.5, label='Import tariff')
ax2.plot(ts, df['export_price_gbp_per_kwh'].iloc[t_start:t_end] * 100, color=C_EXP, linewidth=1.5, label='Export price')
ax2.set_ylabel('Price (p/kWh)')
ax2.set_xlabel('Time')
ax2.legend(loc='upper right')
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))
plt.tight_layout()
plt.savefig(f'{OUT}/fig1_load_pv_tariff.png')
plt.close()
print("✓ Figure 1: Load profiles and tariffs")

# ============================================================
# FIGURE 2: SOC comparison — both policies (full 14 days)
# ============================================================
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(sc['timestamp'], sc['soc'], color=C_SC, linewidth=1.2, label='Self-consumption')
ax.plot(lp['timestamp'], lp['soc'], color=C_LP, linewidth=1.2, label='LP optimal')
ax.axhline(y=5.0, color='grey', linestyle='--', alpha=0.5, linewidth=0.8, label='Initial SOC (5 kWh)')
ax.fill_between(sc['timestamp'], 0, 10, alpha=0.03, color='grey')
ax.set_ylabel('State of Charge (kWh)')
ax.set_xlabel('Time')
ax.set_title('Battery SOC Time Series — Self-Consumption vs LP Optimal')
ax.set_ylim(-0.2, 10.5)
ax.legend(loc='upper right')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
plt.tight_layout()
plt.savefig(f'{OUT}/fig2_soc_comparison.png')
plt.close()
print("✓ Figure 2: SOC comparison")

# ============================================================
# FIGURE 3: Energy flow stacked area — LP optimal (3 days)
# ============================================================
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ts = lp['timestamp'].iloc[t_start:t_end]

# Supply side
ax = axes[0]
ax.fill_between(ts, 0, lp['pv'].iloc[t_start:t_end] - lp['p_ch'].iloc[t_start:t_end] - lp['p_exp'].iloc[t_start:t_end],
                alpha=0.6, color=C_PV, label='PV → Load')
ax.fill_between(ts, 0, lp['p_dis'].iloc[t_start:t_end], alpha=0.6, color=C_BATT, label='Battery discharge')
ax.fill_between(ts, lp['p_dis'].iloc[t_start:t_end],
                lp['p_dis'].iloc[t_start:t_end] + lp['p_imp'].iloc[t_start:t_end],
                alpha=0.6, color=C_GRID, label='Grid import')
ax.plot(ts, lp['load'].iloc[t_start:t_end], color=C_LOAD, linewidth=1.5, linestyle='--', label='Total load')
ax.set_ylabel('Power (kW)')
ax.set_title('LP Optimal — Energy Supply Breakdown (3 days)')
ax.legend(loc='upper right', ncol=4)
ax.set_ylim(bottom=0)

# Battery action + SOC
ax2 = axes[1]
ax2.bar(ts, lp['p_ch'].iloc[t_start:t_end], width=0.035, color=C_BATT, alpha=0.6, label='Charging')
ax2.bar(ts, -lp['p_dis'].iloc[t_start:t_end], width=0.035, color=C_EXP, alpha=0.6, label='Discharging')
ax2_twin = ax2.twinx()
ax2_twin.plot(ts, lp['soc'].iloc[t_start:t_end], color=C_BATT, linewidth=2, label='SOC')
ax2_twin.set_ylabel('SOC (kWh)', color=C_BATT)
ax2.set_ylabel('Battery Power (kW)')
ax2.set_xlabel('Time')
ax2.legend(loc='upper left')
ax2_twin.legend(loc='upper right')
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))
ax2.set_ylim(-5.5, 5.5)
ax2_twin.set_ylim(-0.5, 11)
plt.tight_layout()
plt.savefig(f'{OUT}/fig3_energy_flows_lp.png')
plt.close()
print("✓ Figure 3: Energy flows LP")

# ============================================================
# FIGURE 4: Cost comparison bar chart
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
costs = {
    'No Battery\n(Baseline)': baseline['cost'].sum(),
    'Self-\nConsumption': sc['cost'].sum(),
    'LP\nOptimal': lp['cost'].sum()
}
bars = ax.bar(costs.keys(), costs.values(), color=[C_BASE, C_SC, C_LP],
              width=0.5, edgecolor='white', linewidth=1.5)

# Add value labels
for bar, val in zip(bars, costs.values()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
            f'£{val:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=12)

# Add saving annotations
ax.annotate(f'−£{baseline["cost"].sum() - sc["cost"].sum():.2f}\n(−{(1-sc["cost"].sum()/baseline["cost"].sum())*100:.1f}%)',
            xy=(1, sc['cost'].sum()), xytext=(1.4, sc['cost'].sum() + 10),
            fontsize=9, color=C_SC, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color=C_SC, lw=1.5))
ax.annotate(f'−£{baseline["cost"].sum() - lp["cost"].sum():.2f}\n(−{(1-lp["cost"].sum()/baseline["cost"].sum())*100:.1f}%)',
            xy=(2, lp['cost'].sum()), xytext=(2.4, lp['cost'].sum() + 10),
            fontsize=9, color=C_LP, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color=C_LP, lw=1.5))

ax.set_ylabel('Total Community Cost (£)')
ax.set_title('14-Day Community Electricity Cost Comparison')
ax.set_ylim(0, 130)
plt.tight_layout()
plt.savefig(f'{OUT}/fig4_cost_comparison.png')
plt.close()
print("✓ Figure 4: Cost comparison")

# ============================================================
# FIGURE 5: Daily cost profile — when does LP beat SC?
# ============================================================
sc['date'] = sc['timestamp'].dt.date
lp['date'] = lp['timestamp'].dt.date

daily_sc = sc.groupby('date')['cost'].sum()
daily_lp = lp.groupby('date')['cost'].sum()

fig, ax = plt.subplots(figsize=(10, 4.5))
x = range(len(daily_sc))
width = 0.35
ax.bar([i - width/2 for i in x], daily_sc.values, width, color=C_SC, alpha=0.8, label='Self-consumption')
ax.bar([i + width/2 for i in x], daily_lp.values, width, color=C_LP, alpha=0.8, label='LP optimal')
ax.set_xticks(list(x))
ax.set_xticklabels([str(d)[5:] for d in daily_sc.index], rotation=45)
ax.set_ylabel('Daily Cost (£)')
ax.set_xlabel('Date')
ax.set_title('Daily Cost — Self-Consumption vs LP Optimal')
ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT}/fig5_daily_cost.png')
plt.close()
print("✓ Figure 5: Daily cost")

# ============================================================
# FIGURE 6: LP battery behaviour vs tariff — shows price awareness
# ============================================================
fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True, gridspec_kw={'height_ratios': [1.5, 1]})

# Pick 2 days
t_s, t_e = 72, 120
ts = lp['timestamp'].iloc[t_s:t_e]

ax = axes[0]
ax.fill_between(ts, 0, lp['p_ch'].iloc[t_s:t_e], alpha=0.6, color=C_BATT, label='Charging')
ax.fill_between(ts, 0, -lp['p_dis'].iloc[t_s:t_e], alpha=0.6, color=C_EXP, label='Discharging')
ax_soc = ax.twinx()
ax_soc.plot(ts, lp['soc'].iloc[t_s:t_e], color=C_BATT, linewidth=2, linestyle='--', label='SOC')
ax_soc.set_ylabel('SOC (kWh)')
ax.set_ylabel('Battery Power (kW)')
ax.set_title('LP Optimal — Battery Dispatch vs Import Tariff')
ax.legend(loc='upper left')
ax_soc.legend(loc='upper right')

ax2 = axes[1]
ax2.fill_between(ts, 0, lp['pi_imp'].iloc[t_s:t_e] * 100, alpha=0.3, color=C_IMP)
ax2.plot(ts, lp['pi_imp'].iloc[t_s:t_e] * 100, color=C_IMP, linewidth=1.5, label='Import tariff')
ax2.axhline(y=lp['pi_exp'].iloc[t_s:t_e].mean() * 100, color=C_EXP, linestyle='--', alpha=0.6, label='Export price (avg)')
ax2.set_ylabel('Price (p/kWh)')
ax2.set_xlabel('Time')
ax2.legend(loc='upper right')
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M'))
plt.tight_layout()
plt.savefig(f'{OUT}/fig6_lp_vs_tariff.png')
plt.close()
print("✓ Figure 6: LP vs tariff")

# ============================================================
# FIGURE 7: Fairness — Shapley vs Proportional allocation
# ============================================================
# Reproduce the numbers
loads_names = ['Load 1', 'Load 2', 'Load 3']
standalone = [25.34, 37.19, 50.63]
proportional = [18.34, 26.92, 36.65]
shapley_alloc = [15.54, 26.96, 39.42]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left: allocated costs
ax = axes[0]
x = np.arange(3)
w = 0.25
ax.bar(x - w, standalone, w, color=C_BASE, alpha=0.8, label='Standalone')
ax.bar(x, proportional, w, color=C_SC, alpha=0.8, label='Proportional')
ax.bar(x + w, shapley_alloc, w, color=C_LP, alpha=0.8, label='Shapley')
ax.set_xticks(x)
ax.set_xticklabels(loads_names)
ax.set_ylabel('Allocated Cost (£)')
ax.set_title('Cost Allocation Comparison')
ax.legend()

# Right: savings percentage
ax2 = axes[1]
prop_saving_pct = [(s - p) / s * 100 for s, p in zip(standalone, proportional)]
shap_saving_pct = [(s - sh) / s * 100 for s, sh in zip(standalone, shapley_alloc)]
ax2.bar(x - w/2, prop_saving_pct, w, color=C_SC, alpha=0.8, label='Proportional')
ax2.bar(x + w/2, shap_saving_pct, w, color=C_LP, alpha=0.8, label='Shapley')
ax2.set_xticks(x)
ax2.set_xticklabels(loads_names)
ax2.set_ylabel('Saving (%)')
ax2.set_title('Savings Distribution by Allocation Method')
ax2.legend()

plt.tight_layout()
plt.savefig(f'{OUT}/fig7_fairness.png')
plt.close()
print("✓ Figure 7: Fairness allocation")

# ============================================================
# FIGURE 8: Grid dependency — import reduction
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))

# Hourly grid import by time of day, averaged across days
sc['hour'] = sc['timestamp'].dt.hour
lp['hour'] = lp['timestamp'].dt.hour

baseline_hourly = pd.DataFrame({
    'hour': df['timestamp'].dt.hour,
    'p_imp': np.maximum(df['total_load_kw'] - df['pv_kw'], 0)
})

avg_base = baseline_hourly.groupby('hour')['p_imp'].mean()
avg_sc = sc.groupby('hour')['p_imp'].mean()
avg_lp = lp.groupby('hour')['p_imp'].mean()

ax.plot(avg_base.index, avg_base.values, color=C_BASE, linewidth=2, marker='o', markersize=4, label='No battery')
ax.plot(avg_sc.index, avg_sc.values, color=C_SC, linewidth=2, marker='s', markersize=4, label='Self-consumption')
ax.plot(avg_lp.index, avg_lp.values, color=C_LP, linewidth=2, marker='^', markersize=4, label='LP optimal')
ax.fill_between(avg_base.index, avg_lp.values, avg_base.values, alpha=0.15, color=C_LP)
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Average Grid Import (kW)')
ax.set_title('Average Hourly Grid Import Profile')
ax.legend()
ax.set_xlim(0, 23)
ax.set_xticks(range(0, 24, 3))
plt.tight_layout()
plt.savefig(f'{OUT}/fig8_grid_import_profile.png')
plt.close()
print("✓ Figure 8: Grid import profile")

# ============================================================
# FIGURE 9: Verification evidence — energy balance residuals
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 6))

for idx, (name, res, col) in enumerate([('Self-Consumption', sc, C_SC), ('LP Optimal', lp, C_LP)]):
    # Energy balance residual
    lhs = res['pv'] + res['p_dis'] + res['p_imp']
    rhs = res['load'] + res['p_ch'] + res['p_exp']
    residual = lhs - rhs

    ax = axes[0, idx]
    ax.plot(residual.values, color=col, linewidth=0.5)
    ax.set_title(f'{name} — Bus Energy Balance Residual')
    ax.set_ylabel('Residual (kW)')
    ax.set_xlabel('Timestep')
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))

    # SOC trajectory with bounds
    ax2 = axes[1, idx]
    ax2.plot(res['soc'].values, color=col, linewidth=1)
    ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5, linewidth=0.8)
    ax2.axhline(y=10, color='red', linestyle='--', alpha=0.5, linewidth=0.8)
    ax2.axhline(y=5, color='grey', linestyle=':', alpha=0.5, linewidth=0.8)
    ax2.set_title(f'{name} — SOC with Bounds')
    ax2.set_ylabel('SOC (kWh)')
    ax2.set_xlabel('Timestep')
    ax2.set_ylim(-0.5, 11)

plt.tight_layout()
plt.savefig(f'{OUT}/fig9_verification.png')
plt.close()
print("✓ Figure 9: Verification evidence")

# ============================================================
# FIGURE 10: Peak coincidence — load diversity
# ============================================================
fig, ax = plt.subplots(figsize=(10, 4.5))

load1 = df['load1_kw'].values
load2 = df['load2_kw'].values
load3 = df['load3_kw'].values
total = load1 + load2 + load3

# Coincidence factor = peak(total) / (peak(L1) + peak(L2) + peak(L3))
cf = total.max() / (load1.max() + load2.max() + load3.max())

# Show hourly average profiles
hourly = df.copy()
hourly['hour'] = hourly['timestamp'].dt.hour
avg_l1 = hourly.groupby('hour')['load1_kw'].mean()
avg_l2 = hourly.groupby('hour')['load2_kw'].mean()
avg_l3 = hourly.groupby('hour')['load3_kw'].mean()
avg_tot = avg_l1 + avg_l2 + avg_l3
avg_sum_peaks = avg_l1.max() + avg_l2.max() + avg_l3.max()

ax.stackplot(avg_l1.index, avg_l1.values, avg_l2.values, avg_l3.values,
             colors=[C_L1, C_L2, C_L3], alpha=0.6, labels=['Load 1', 'Load 2', 'Load 3'])
ax.plot(avg_tot.index, avg_tot.values, color=C_LOAD, linewidth=2, label='Total (actual)')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Average Power (kW)')
ax.set_title(f'Average Daily Load Profiles — Coincidence Factor = {cf:.3f}')
ax.legend(loc='upper left')
ax.set_xlim(0, 23)
ax.set_xticks(range(0, 24, 3))
plt.tight_layout()
plt.savefig(f'{OUT}/fig10_load_diversity.png')
plt.close()
print("✓ Figure 10: Load diversity")

# ============================================================
# FIGURE 11: Cumulative cost over time
# ============================================================
fig, ax = plt.subplots(figsize=(12, 4.5))
baseline_cost_cum = baseline['cost'].cumsum()
sc_cost_cum = sc['cost'].cumsum()
lp_cost_cum = lp['cost'].cumsum()

ax.plot(sc['timestamp'], baseline_cost_cum.values, color=C_BASE, linewidth=1.5, label='No battery')
ax.plot(sc['timestamp'], sc_cost_cum.values, color=C_SC, linewidth=1.5, label='Self-consumption')
ax.plot(lp['timestamp'], lp_cost_cum.values, color=C_LP, linewidth=1.5, label='LP optimal')
ax.fill_between(sc['timestamp'], lp_cost_cum.values, baseline_cost_cum.values, alpha=0.1, color=C_LP)
ax.set_ylabel('Cumulative Cost (£)')
ax.set_xlabel('Time')
ax.set_title('Cumulative Community Electricity Cost')
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
plt.tight_layout()
plt.savefig(f'{OUT}/fig11_cumulative_cost.png')
plt.close()
print("✓ Figure 11: Cumulative cost")

print(f"\nAll figures saved to {OUT}/")
