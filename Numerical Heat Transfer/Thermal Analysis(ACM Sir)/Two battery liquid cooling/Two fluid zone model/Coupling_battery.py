import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# 1. PARAMETERS (Unmerged Boundary Layers)
# ==========================================
# Geometry
L_cell = 0.195; H_cell = 0.125; W_cell = 0.007
Area_face = L_cell * H_cell 

# Battery Properties
Cp_core = 1000.0; Cp_case = 900.0; k_batt = 1.0 
M_cell = 2600.0 * L_cell * H_cell * W_cell  

# PCM Properties
t_pcm = 0.006; k_pcm = 0.2          
Cp_pcm_base = 1500.0; L_fusion = 198050.0  
T_solidus = 29.0; T_liquidus = 34.0; gamma = 3.1
M_pcm1 = M_pcm2 = (Area_face * t_pcm * 860.0) / 2.0

# Liquid Coolant Properties
Rho_fluid = 1060.0; Cp_fluid = 3300.0
k_fluid = 0.4; mu_fluid = 0.003
Flow_rate_LPM = 0.8  # Flow rate in Liters Per Minute
M_dot = (Flow_rate_LPM / 60000.0) * Rho_fluid 
M_dot_half = M_dot / 2.0  # Split mass flow for each boundary layer
Area_flow = 0.0002
M_fluid_half = (Area_flow * L_cell * Rho_fluid) / 2.0

# Electrical Load
Capacity_Ah = 40.0; R_int = 0.0015 
I_disch = 3.0 * Capacity_Ah; I_chg = 1.0 * Capacity_Ah   
t_disch = 1200; t_rest = 600; t_chg = 3600
cycle_len = t_disch + t_rest + t_chg + t_rest

# ==========================================
# 2. BLASIUS CORRELATION FOR FLAT PLATE
# ==========================================
Velocity = M_dot / (Rho_fluid * Area_flow)
Re_L = (Rho_fluid * Velocity * L_cell) / mu_fluid
Pr = (Cp_fluid * mu_fluid) / k_fluid

# Blasius Equation for average Nusselt number over a flat plate (Laminar)
Nu_L = 0.664 * (Re_L**0.5) * (Pr**(1.0/3.0))
h_conv = (Nu_L * k_fluid) / L_cell

print(f"--- Fluid Dynamics ---")
print(f"Velocity: {Velocity:.4f} m/s")
print(f"Reynolds No (Re_L): {Re_L:.1f} (Laminar)")
print(f"Calculated h_conv: {h_conv:.1f} W/m2K")
print(f"----------------------\n")

# Thermal Resistances
R_batt_int = (W_cell / 4.0) / (k_batt * Area_face)
R_bp = (1.0 / (1000.0 * Area_face)) + ((t_pcm / 4.0) / (k_pcm * Area_face))
R_pp = (t_pcm / 2.0) / (k_pcm * Area_face)
R_pe = ((t_pcm / 4.0) / (k_pcm * Area_face)) + (1.0 / (h_conv * Area_face))

# Fluid Mixing Resistance (Cross-channel coupling)
h_mix = 80.0 
R_mix = 1.0 / (h_mix * Area_face)

# ==========================================
# 3. PHYSICS & DYNAMICS
# ==========================================
def get_heat_gen(t):
    t_mod = t % cycle_len
    if t_mod < t_disch: return R_int * (I_disch**2)
    elif t_mod < (t_disch + t_rest): return 0.0                  
    elif t_mod < (t_disch + t_rest + t_chg): return R_int * (I_chg**2)   
    else: return 0.0                  

def get_Cp_eff(T):
    Tm = 31.5; dT = 5.0
    u = (2 * gamma * (T - Tm)) / dT
    return Cp_pcm_base + (L_fusion * (2 * gamma / dT) * (1.0 / np.pi) * (1.0 / (1.0 + u**2)))

def get_liquid_fraction(T):
    Tm = 31.5; dT = 5.0
    u = (2 * gamma * (T - Tm)) / dT
    return (1.0 / np.pi) * (np.arctan(u) + np.pi / 2.0)

def system_dynamics(t, y):
    T1_c, T1_s, T1_p1, T1_p2 = y[0:4] # Bat 1 (Faulty)
    T2_c, T2_s, T2_p1, T2_p2 = y[4:8] # Bat 2 (Healthy)
    T_f1, T_f2 = y[8:10]              # Unmerged fluid nodes

    Q_normal = get_heat_gen(t)
    
    # 5% STEP INCREASE PER CYCLE for Battery 1
    current_cycle = int(t // cycle_len)
    Q_gen1 = Q_normal * (1.0 + (0.05 * current_cycle))
    Q_gen2 = Q_normal # Battery 2 remains perfectly healthy

    Cp_1, Cp_2 = get_Cp_eff(T1_p1), get_Cp_eff(T1_p2)
    Cp_3, Cp_4 = get_Cp_eff(T2_p1), get_Cp_eff(T2_p2)

    # Battery 1
    dT1_c = (Q_gen1 + (T1_s - T1_c)/R_batt_int) / (0.8 * M_cell * Cp_core)
    dT1_s = ((T1_c - T1_s)/R_batt_int + (T1_p1 - T1_s)/R_bp) / (0.2 * M_cell * Cp_case)
    dT1_p1 = ((T1_s - T1_p1)/R_bp + (T1_p2 - T1_p1)/R_pp) / (M_pcm1 * Cp_1)
    dT1_p2 = ((T1_p1 - T1_p2)/R_pp + (T_f1 - T1_p2)/R_pe) / (M_pcm2 * Cp_2)

    # Battery 2
    dT2_c = (Q_gen2 + (T2_s - T2_c)/R_batt_int) / (0.8 * M_cell * Cp_core)
    dT2_s = ((T2_c - T2_s)/R_batt_int + (T2_p1 - T2_s)/R_bp) / (0.2 * M_cell * Cp_case)
    dT2_p1 = ((T2_s - T2_p1)/R_bp + (T2_p2 - T2_p1)/R_pp) / (M_pcm1 * Cp_3)
    dT2_p2 = ((T2_p1 - T2_p2)/R_pp + (T_f2 - T2_p2)/R_pe) / (M_pcm2 * Cp_4)

    # Fluid Nodes (Bidirectional Coupling)
    T_inlet = 25.0
    Q_mix_1_to_2 = (T_f1 - T_f2) / R_mix # Cross-channel heat transfer
    
    dT_f1 = (((T1_p2 - T_f1)/R_pe) - Q_mix_1_to_2 + (M_dot_half * Cp_fluid * (T_inlet - T_f1))) / (M_fluid_half * Cp_fluid)
    dT_f2 = (((T2_p2 - T_f2)/R_pe) + Q_mix_1_to_2 + (M_dot_half * Cp_fluid * (T_inlet - T_f2))) / (M_fluid_half * Cp_fluid)

    return [dT1_c, dT1_s, dT1_p1, dT1_p2, dT2_c, dT2_s, dT2_p1, dT2_p2, dT_f1, dT_f2]

# ==========================================
# 4. RUN SIMULATION & EXTRACT ANALYSIS
# ==========================================
duration = cycle_len * 10
sol = solve_ivp(system_dynamics, [0, duration], [25.0]*10, method='RK45', 
                t_eval=np.linspace(0, duration, 2000))

T1_core, T2_core = sol.y[0], sol.y[4]
T_f1, T_f2 = sol.y[8], sol.y[9]
lf1 = np.array([get_liquid_fraction(y) for y in sol.y[2]])
lf2 = np.array([get_liquid_fraction(y) for y in sol.y[6]])
Q_cross = (T_f1 - T_f2) / R_mix
t_hours = sol.t / 3600

# Automated Analysis Output
print(f"--- Thermal Coupling Analysis ---")
# Check when Battery 2 crosses 45C (Danger Zone)
danger_idx = np.where(T2_core > 45.0)[0]
if len(danger_idx) > 0:
    t_danger = t_hours[danger_idx[0]]
    cycle_danger = (t_danger * 3600) / cycle_len
    print(f"1. Healthy Bat 2 enters Danger Zone (>45°C) at {t_danger:.2f} hours (Cycle {cycle_danger:.1f})")
    print(f"   -> Parasitic Heat Flow (F1 to F2) at this moment: {Q_cross[danger_idx[0]]:.2f} W")
else:
    print(f"1. Healthy Bat 2 NEVER enters the Danger Zone. Max Temp: {np.max(T2_core):.2f}°C")

# Check when Battery 2 PCM fully melts (Loss of thermal buffer)
melt_idx = np.where(lf2 >= 0.98)[0]
if len(melt_idx) > 0:
    t_melt = t_hours[melt_idx[0]]
    cycle_melt = (t_melt * 3600) / cycle_len
    print(f"2. Healthy Bat 2 PCM fully melts at {t_melt:.2f} hours (Cycle {cycle_melt:.1f}).")
    print(f"   -> It has lost its thermal buffer due to fluid heating.")
else:
    print(f"2. Healthy Bat 2 PCM never fully melts. Peak Liquid Fraction: {np.max(lf2):.2f}")

print(f"3. Max Coupled Heat Transfer across fluid: {np.max(Q_cross):.2f} Watts")
print(f"---------------------------------\n")

# ==========================================
# 5. PLOTTING
# ==========================================
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# A. Unmerged Fluid Temperatures
ax = axs[0, 0]
ax.plot(t_hours, T_f1, 'r-', linewidth=2, label='Fluid 1 (Faulty Side)')
ax.plot(t_hours, T_f2, 'b-', linewidth=2, label='Fluid 2 (Healthy Side)')
ax.set_title('(A) Distinct Thermal Boundary Layers')
ax.set_ylabel('Fluid Temp (°C)')
ax.set_xlabel('Time (Hours)')
ax.grid(True, alpha=0.3)
ax.legend()

# B. Core Temperatures
ax = axs[0, 1]
ax.plot(t_hours, T1_core, 'r-', linewidth=1.5, label='Bat 1 Core (+5% Fault/cycle)')
ax.plot(t_hours, T2_core, 'b-', linewidth=1.5, label='Bat 2 Core (Healthy Base)')
ax.axhline(y=45, color='k', linestyle='--', label='Danger Zone (45°C)')
ax.set_title('(B) Battery Core Temperatures')
ax.set_ylabel('Temperature (°C)')
ax.set_xlabel('Time (Hours)')
ax.grid(True, alpha=0.3)
ax.legend()

# C. PCM Health State
ax = axs[1, 0]
ax.plot(t_hours, lf1, 'r-', label='Bat 1 PCM')
ax.plot(t_hours, lf2, 'b-', label='Bat 2 PCM')
ax.axhline(y=1.0, color='k', linestyle=':', label='Full Melt (Failure)')
ax.set_title('(C) PCM Melt Fraction')
ax.set_ylabel('Liquid Fraction')
ax.set_xlabel('Time (Hours)')
ax.grid(True, alpha=0.3)
ax.legend()

# D. Bidirectional Coupling
ax = axs[1, 1]
ax.plot(t_hours, Q_cross, 'g-', linewidth=2, label='Cross-Channel Heat (F1 -> F2)')
ax.set_title('(D) Bidirectional Fluid Coupling Heat')
ax.set_ylabel('Heat Transfer Across Fluid (Watts)')
ax.set_xlabel('Time (Hours)')
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.show()