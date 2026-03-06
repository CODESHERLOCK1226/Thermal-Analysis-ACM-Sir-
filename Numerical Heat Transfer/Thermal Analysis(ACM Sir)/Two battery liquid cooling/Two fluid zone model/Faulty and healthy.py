import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# 1. COMMON PARAMETERS & GEOMETRY
# ==========================================
L_cell = 0.195; H_cell = 0.125; W_cell = 0.007
Area_face = L_cell * H_cell 

Cp_core = 1000.0; Cp_case = 900.0; k_batt = 1.0 
M_cell = 2600.0 * L_cell * H_cell * W_cell  

t_pcm = 0.006  # 6mm thermal interface layer
k_pcm = 0.2          
Cp_pcm_base = 1500.0; L_fusion = 198050.0  
T_solidus = 29.0; T_liquidus = 34.0; gamma = 3.1
M_pcm1 = M_pcm2 = (Area_face * t_pcm * 860.0) / 2.0

Rho_fluid = 1060.0; Cp_fluid = 3300.0
k_fluid = 0.4; mu_fluid = 0.003

Gap_width = 0.004  # 4mm cooling channel gap
Area_flow = Gap_width * H_cell 
M_fluid_total = Area_flow * L_cell * Rho_fluid

Capacity_Ah = 40.0
I_disch_base = 1.5 * Capacity_Ah  
I_chg_base = 0.5 * Capacity_Ah    
t_disch = 1200; t_rest = 600; t_chg = 3600
cycle_len = t_disch + t_rest + t_chg + t_rest
Pr = (Cp_fluid * mu_fluid) / k_fluid

# ==========================================
# 2. SHARED PHYSICS FUNCTIONS
# ==========================================
def get_R_elec(T_core):
    T_calc = min(T_core, 65.0) 
    R_mOhm = 12.407 - 0.5345*T_calc + 0.0134*(T_calc**2) - 0.0001*(T_calc**3)
    return R_mOhm * 1e-3

def get_heat_gen(t, T_core, is_faulty=False):
    R_elec = get_R_elec(T_core)
    current_cycle = int(t // cycle_len)
    
    if is_faulty:
        I_disch = I_disch_base * (1.05 ** current_cycle)
        I_chg = I_chg_base * (1.05 ** current_cycle)
    else:
        I_disch = I_disch_base
        I_chg = I_chg_base
        
    t_mod = t % cycle_len
    if t_mod < t_disch: return R_elec * (I_disch**2)
    elif t_mod < (t_disch + t_rest): return 0.0                  
    elif t_mod < (t_disch + t_rest + t_chg): return R_elec * (I_chg**2)   
    else: return 0.0                  

def get_Cp_eff(T):
    Tm = 31.5; dT = 5.0
    u = (2 * gamma * (T - Tm)) / dT
    return Cp_pcm_base + (L_fusion * (2 * gamma / dT) * (1.0 / np.pi) * (1.0 / (1.0 + u**2)))

# ==========================================
# 3. HEALTHY CASE SETUP (1-NODE, 0.5 LPM)
# ==========================================
Flow_rate_LPM_H = 0.5  
M_dot_H = (Flow_rate_LPM_H / 60000.0) * Rho_fluid 
Velocity_H = M_dot_H / (Rho_fluid * Area_flow)
Re_L_H = (Rho_fluid * Velocity_H * L_cell) / mu_fluid
Nu_L_H = 0.664 * (Re_L_H**0.5) * (Pr**(1.0/3.0))
h_conv_H = (Nu_L_H * k_fluid) / L_cell

R_batt_int_H = (W_cell / 4.0) / (k_batt * Area_face)
R_bp_H = (1.0 / (1000.0 * Area_face)) + ((t_pcm / 4.0) / (k_pcm * Area_face))
R_pp_H = (t_pcm / 2.0) / (k_pcm * Area_face)
R_pe_H = ((t_pcm / 4.0) / (k_pcm * Area_face)) + (1.0 / (h_conv_H * Area_face))

def sys_healthy(t, y):
    T1_c, T1_s, T1_p1, T1_p2, T2_c, T2_s, T2_p1, T2_p2, T_f = y 

    Q1 = get_heat_gen(t, T1_c, is_faulty=False)
    Q2 = get_heat_gen(t, T2_c, is_faulty=False)
    
    Cp_1, Cp_2 = get_Cp_eff(T1_p1), get_Cp_eff(T1_p2)
    Cp_3, Cp_4 = get_Cp_eff(T2_p1), get_Cp_eff(T2_p2)

    dT1_c = (Q1 + (T1_s - T1_c)/R_batt_int_H) / (0.8 * M_cell * Cp_core)
    dT1_s = ((T1_c - T1_s)/R_batt_int_H + (T1_p1 - T1_s)/R_bp_H) / (0.2 * M_cell * Cp_case)
    dT1_p1 = ((T1_s - T1_p1)/R_bp_H + (T1_p2 - T1_p1)/R_pp_H) / (M_pcm1 * Cp_1)
    dT1_p2 = ((T1_p1 - T1_p2)/R_pp_H + (T_f - T1_p2)/R_pe_H) / (M_pcm2 * Cp_2)

    dT2_c = (Q2 + (T2_s - T2_c)/R_batt_int_H) / (0.8 * M_cell * Cp_core)
    dT2_s = ((T2_c - T2_s)/R_batt_int_H + (T2_p1 - T2_s)/R_bp_H) / (0.2 * M_cell * Cp_case)
    dT2_p1 = ((T2_s - T2_p1)/R_bp_H + (T2_p2 - T2_p1)/R_pp_H) / (M_pcm1 * Cp_3)
    dT2_p2 = ((T2_p1 - T2_p2)/R_pp_H + (T_f - T2_p2)/R_pe_H) / (M_pcm2 * Cp_4)

    dT_f = (((T1_p2 - T_f)/R_pe_H) + ((T2_p2 - T_f)/R_pe_H) + M_dot_H * Cp_fluid * (25.0 - T_f)) / (M_fluid_total * Cp_fluid)

    return [dT1_c, dT1_s, dT1_p1, dT1_p2, dT2_c, dT2_s, dT2_p1, dT2_p2, dT_f]

# ==========================================
# 4. FAULTY CASE SETUP (2-NODE, 0.005 LPM)
# ==========================================
Flow_rate_LPM_F = 0.005  
M_dot_F = (Flow_rate_LPM_F / 60000.0) * Rho_fluid 
M_dot_half_F = M_dot_F / 2.0  
M_fluid_half_F = M_fluid_total / 2.0
h_mix_F = 1e4
R_mix_F = 1.0 / (h_mix_F * Area_face)

Velocity_F = M_dot_F / (Rho_fluid * Area_flow)
Re_L_F = (Rho_fluid * Velocity_F * L_cell) / mu_fluid
Nu_L_F = 0.664 * (Re_L_F**0.5) * (Pr**(1.0/3.0))
h_conv_F = (Nu_L_F * k_fluid) / L_cell

R_batt_int_F = (W_cell / 4.0) / (k_batt * Area_face)
R_bp_F = (1.0 / (1000.0 * Area_face)) + ((t_pcm / 4.0) / (k_pcm * Area_face))
R_pp_F = (t_pcm / 2.0) / (k_pcm * Area_face)
R_pe_F = ((t_pcm / 4.0) / (k_pcm * Area_face)) + (1.0 / (h_conv_F * Area_face))

def sys_faulty(t, y):
    T1_c, T1_s, T1_p1, T1_p2, T2_c, T2_s, T2_p1, T2_p2, T_f1, T_f2 = y 

    Q1 = get_heat_gen(t, T1_c, is_faulty=True)
    Q2 = get_heat_gen(t, T2_c, is_faulty=False)
    
    Cp_1, Cp_2 = get_Cp_eff(T1_p1), get_Cp_eff(T1_p2)
    Cp_3, Cp_4 = get_Cp_eff(T2_p1), get_Cp_eff(T2_p2)

    dT1_c = (Q1 + (T1_s - T1_c)/R_batt_int_F) / (0.8 * M_cell * Cp_core)
    dT1_s = ((T1_c - T1_s)/R_batt_int_F + (T1_p1 - T1_s)/R_bp_F) / (0.2 * M_cell * Cp_case)
    dT1_p1 = ((T1_s - T1_p1)/R_bp_F + (T1_p2 - T1_p1)/R_pp_F) / (M_pcm1 * Cp_1)
    dT1_p2 = ((T1_p1 - T1_p2)/R_pp_F + (T_f1 - T1_p2)/R_pe_F) / (M_pcm2 * Cp_2)

    dT2_c = (Q2 + (T2_s - T2_c)/R_batt_int_F) / (0.8 * M_cell * Cp_core)
    dT2_s = ((T2_c - T2_s)/R_batt_int_F + (T2_p1 - T2_s)/R_bp_F) / (0.2 * M_cell * Cp_case)
    dT2_p1 = ((T2_s - T2_p1)/R_bp_F + (T2_p2 - T2_p1)/R_pp_F) / (M_pcm1 * Cp_3)
    dT2_p2 = ((T2_p1 - T2_p2)/R_pp_F + (T_f2 - T2_p2)/R_pe_F) / (M_pcm2 * Cp_4)

    Q_mix = (T_f1 - T_f2) / R_mix_F 
    dT_f1 = (((T1_p2 - T_f1)/R_pe_F) - Q_mix + M_dot_half_F * Cp_fluid * (25.0 - T_f1)) / (M_fluid_half_F * Cp_fluid)
    dT_f2 = (((T2_p2 - T_f2)/R_pe_F) + Q_mix + M_dot_half_F * Cp_fluid * (25.0 - T_f2)) / (M_fluid_half_F * Cp_fluid)

    return [dT1_c, dT1_s, dT1_p1, dT1_p2, dT2_c, dT2_s, dT2_p1, dT2_p2, dT_f1, dT_f2]

# ==========================================
# 5. RUN BOTH SIMULATIONS
# ==========================================
duration = cycle_len * 7 
t_eval = np.linspace(0, duration, 2000)

print("Running Healthy Case...")
sol_H = solve_ivp(sys_healthy, [0, duration], [25.0]*9, method='Radau', t_eval=t_eval)

print("Running Faulty Case...")
sol_F = solve_ivp(sys_faulty, [0, duration], [25.0]*10, method='Radau', t_eval=t_eval)

t_hours = sol_H.t / 3600

# ==========================================
# 6. PLOT EVERYTHING ON ONE GRAPH
# ==========================================
plt.figure(figsize=(10, 6))

# Plotting ONLY Battery 2 (Index 4) from both simulations onto a single pair of axes
plt.plot(t_hours, sol_H.y[4], 'g-', linewidth=3, label='Battery 2 Core (Fully Healthy Pack)')
plt.plot(t_hours, sol_F.y[4], 'r--', linewidth=2, label='Battery 2 Core (Neighbor is Faulty)')

# Highlighting the thermal penalty imposed on the healthy battery
plt.fill_between(t_hours, sol_H.y[4], sol_F.y[4], color='red', alpha=0.15, label='Heat Absorbed from Faulty Neighbor')

plt.title('Comparison of Battery 2 Core Temperature', fontsize=14, fontweight='bold')
plt.ylabel('Temperature (°C)', fontsize=12)
plt.xlabel('Time (Hours)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend(loc='upper left', fontsize=11)

# Display the single, unified plot
plt.tight_layout()
plt.show()