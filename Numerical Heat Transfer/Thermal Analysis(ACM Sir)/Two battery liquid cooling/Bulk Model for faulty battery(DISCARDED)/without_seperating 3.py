import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# 1. PARAMETERS & CORRELATIONS
# ==========================================
L_cell = 0.195; H_cell = 0.125; W_cell = 0.007
Area_face = L_cell * H_cell 

Cp_core = 1000.0; Cp_case = 900.0; k_batt = 1.0 
M_cell = 2600.0 * L_cell * H_cell * W_cell  

t_pcm = 0.006; k_pcm = 0.2          
Cp_pcm_base = 1500.0; L_fusion = 198050.0  
T_solidus = 29.0; T_liquidus = 34.0; gamma = 3.1
M_pcm1 = M_pcm2 = (Area_face * t_pcm * 860.0) / 2.0

Rho_fluid = 1060.0; Cp_fluid = 3300.0
k_fluid = 0.4; mu_fluid = 0.003

# ---> CHOKED FLOW RATE: Set to 0.05 LPM to force thermal propagation <---
Flow_rate_LPM = 0.05  
M_dot = (Flow_rate_LPM / 60000.0) * Rho_fluid 
Area_flow = 0.0002
D_hyd = 0.01
M_fluid = Area_flow * L_cell * Rho_fluid

Capacity_Ah = 40.0
I_disch = 3.0 * Capacity_Ah; I_chg = 1.0 * Capacity_Ah   
t_disch = 1200; t_rest = 600; t_chg = 3600
cycle_len = t_disch + t_rest + t_chg + t_rest

# Dittus-Boelter for Merged Bulk Flow
Velocity = M_dot / (Rho_fluid * Area_flow)
Re = (Rho_fluid * Velocity * D_hyd) / mu_fluid
Pr = (Cp_fluid * mu_fluid) / k_fluid
Nu = 0.023 * (Re**0.8) * (Pr**0.4) 
h_conv = (Nu * k_fluid) / D_hyd

R_batt_int = (W_cell / 4.0) / (k_batt * Area_face)
R_bp = (1.0 / (1000.0 * Area_face)) + ((t_pcm / 4.0) / (k_pcm * Area_face))
R_pp = (t_pcm / 2.0) / (k_pcm * Area_face)
R_pe = ((t_pcm / 4.0) / (k_pcm * Area_face)) + (1.0 / (h_conv * Area_face))

# ==========================================
# 2. PHYSICS & DYNAMICS
# ==========================================
def get_R_elec(T_core):
    """Calculates internal resistance (Ohms) based on cell core temperature"""
    R_mOhm = 12.407 - 0.5345*T_core + 0.0134*(T_core**2) - 0.0001*(T_core**3)
    return R_mOhm * 1e-3

def get_heat_gen(t, T_core):
    """Calculates heat generated based on time cycle and dynamic temperature"""
    R_elec = get_R_elec(T_core)
    t_mod = t % cycle_len
    if t_mod < t_disch: return R_elec * (I_disch**2)
    elif t_mod < (t_disch + t_rest): return 0.0                  
    elif t_mod < (t_disch + t_rest + t_chg): return R_elec * (I_chg**2)   
    else: return 0.0                  

def get_Cp_eff(T):
    Tm = 31.5; dT = 5.0
    u = (2 * gamma * (T - Tm)) / dT
    return Cp_pcm_base + (L_fusion * (2 * gamma / dT) * (1.0 / np.pi) * (1.0 / (1.0 + u**2)))

def system_dynamics(t, y, fault_active):
    T1_c, T1_s, T1_p1, T1_p2 = y[0:4] 
    T2_c, T2_s, T2_p1, T2_p2 = y[4:8] 
    T_f = y[8]             

    Q_normal1 = get_heat_gen(t, T1_c)
    Q_normal2 = get_heat_gen(t, T2_c)
    
    # Apply fault to Battery 1 only if flag is True
    if fault_active:
        current_cycle = int(t // cycle_len)
        fault_multiplier = 1.05 ** current_cycle 
    else:
        fault_multiplier = 1.0 # 100% healthy baseline
        
    Q_gen1 = Q_normal1 * fault_multiplier
    Q_gen2 = Q_normal2 

    Cp_1, Cp_2 = get_Cp_eff(T1_p1), get_Cp_eff(T1_p2)
    Cp_3, Cp_4 = get_Cp_eff(T2_p1), get_Cp_eff(T2_p2)

    dT1_c = (Q_gen1 + (T1_s - T1_c)/R_batt_int) / (0.8 * M_cell * Cp_core)
    dT1_s = ((T1_c - T1_s)/R_batt_int + (T1_p1 - T1_s)/R_bp) / (0.2 * M_cell * Cp_case)
    dT1_p1 = ((T1_s - T1_p1)/R_bp + (T1_p2 - T1_p1)/R_pp) / (M_pcm1 * Cp_1)
    dT1_p2 = ((T1_p1 - T1_p2)/R_pp + (T_f - T1_p2)/R_pe) / (M_pcm2 * Cp_2)

    dT2_c = (Q_gen2 + (T2_s - T2_c)/R_batt_int) / (0.8 * M_cell * Cp_core)
    dT2_s = ((T2_c - T2_s)/R_batt_int + (T2_p1 - T2_s)/R_bp) / (0.2 * M_cell * Cp_case)
    dT2_p1 = ((T2_s - T2_p1)/R_bp + (T2_p2 - T2_p1)/R_pp) / (M_pcm1 * Cp_3)
    dT2_p2 = ((T2_p1 - T2_p2)/R_pp + (T_f - T2_p2)/R_pe) / (M_pcm2 * Cp_4)

    T_inlet = 25.0
    Q_bat1_to_f = (T1_p2 - T_f) / R_pe
    Q_bat2_to_f = (T2_p2 - T_f) / R_pe
    Q_flow = M_dot * Cp_fluid * (T_inlet - T_f)
    
    dT_f = (Q_bat1_to_f + Q_bat2_to_f + Q_flow) / (M_fluid * Cp_fluid)

    return [dT1_c, dT1_s, dT1_p1, dT1_p2, dT2_c, dT2_s, dT2_p1, dT2_p2, dT_f]

# ==========================================
# 3. RUN BOTH SIMULATIONS
# ==========================================
duration = cycle_len * 10
t_eval = np.linspace(0, duration, 2000)
t_hours = t_eval / 3600

# Run 1: Baseline (Bat 1 is healthy)
print("Running Baseline Simulation...")
sol_baseline = solve_ivp(system_dynamics, [0, duration], [25.0]*9, method='RK45', 
                         t_eval=t_eval, args=(False,))

# Run 2: Faulty (Bat 1 is failing)
print("Running Faulty Simulation...")
sol_faulty = solve_ivp(system_dynamics, [0, duration], [25.0]*9, method='RK45', 
                       t_eval=t_eval, args=(True,))

# Extract Battery 2 Core Temps
T2_core_baseline = sol_baseline.y[4]
T2_core_faulty = sol_faulty.y[4]

# Calculate the precise thermal penalty (Delta T)
thermal_penalty = T2_core_faulty - T2_core_baseline

# ==========================================
# 4. PLOTTING THE COMPARISON
# ==========================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={'height_ratios': [2, 1]})

# MAIN GRAPH: Core Temperature Comparison
# ---> Visual Tweaks: Thicker blue line, dashed red line <---
ax1.plot(t_hours, T2_core_baseline, 'b-', linewidth=4, alpha=0.6, label='Bat 2 Core (Neighbor is HEALTHY)')
ax1.plot(t_hours, T2_core_faulty, 'r--', linewidth=2.5, label='Bat 2 Core (Neighbor is FAULTY)')
ax1.axhline(y=45, color='k', linestyle=':', label='Danger Threshold (45°C)')

# Annotate the divergence point
ax1.fill_between(t_hours, T2_core_baseline, T2_core_faulty, color='red', alpha=0.2, label='Parasitic Heat Gain')
ax1.set_title(f'Healthy Battery Core Temp Comparison (Flow = {Flow_rate_LPM} LPM)', fontsize=14, fontweight='bold')
ax1.set_ylabel('Core Temperature (°C)', fontsize=12)
ax1.grid(True, alpha=0.4)
ax1.legend(loc='upper left', fontsize=11)

# SUB-GRAPH: The exact Thermal Penalty
ax2.plot(t_hours, thermal_penalty, 'm-', linewidth=2)
ax2.fill_between(t_hours, 0, thermal_penalty, color='magenta', alpha=0.2)
ax2.set_title('Exact Thermal Penalty Induced by Faulty Neighbor', fontsize=12, fontweight='bold')
ax2.set_ylabel('ΔT Penalty (°C)', fontsize=12)
ax2.set_xlabel('Time (Hours)', fontsize=12)
ax2.grid(True, alpha=0.4)

plt.tight_layout()
plt.show()