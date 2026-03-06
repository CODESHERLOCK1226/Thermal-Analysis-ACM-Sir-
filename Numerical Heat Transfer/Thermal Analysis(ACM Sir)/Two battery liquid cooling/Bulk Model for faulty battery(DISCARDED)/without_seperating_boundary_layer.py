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
Flow_rate_LPM = 0.8  
M_dot = (Flow_rate_LPM / 60000.0) * Rho_fluid 
Area_flow = 0.0002
D_hyd = 0.01
M_fluid = Area_flow * L_cell * Rho_fluid # Total fluid mass in node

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
    """Temp-dependent internal resistance"""
    R_mOhm = 12.407 - 0.5345*T_core + 0.0134*(T_core**2) - 0.0001*(T_core**3)
    return R_mOhm * 1e-3

def get_heat_gen(t, T_core):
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

def get_liquid_fraction(T):
    Tm = 31.5; dT = 5.0
    u = (2 * gamma * (T - Tm)) / dT
    return (1.0 / np.pi) * (np.arctan(u) + np.pi / 2.0)

def system_dynamics(t, y):
    T1_c, T1_s, T1_p1, T1_p2 = y[0:4] 
    T2_c, T2_s, T2_p1, T2_p2 = y[4:8] 
    T_f = y[8] # ONLY ONE FLUID NODE              

    Q_normal1 = get_heat_gen(t, T1_c)
    Q_normal2 = get_heat_gen(t, T2_c)
    
    current_cycle = int(t // cycle_len)
    fault_multiplier = 1.05 ** current_cycle 
    
    Q_gen1 = Q_normal1 * fault_multiplier
    Q_gen2 = Q_normal2 

    Cp_1, Cp_2 = get_Cp_eff(T1_p1), get_Cp_eff(T1_p2)
    Cp_3, Cp_4 = get_Cp_eff(T2_p1), get_Cp_eff(T2_p2)

    dT1_c = (Q_gen1 + (T1_s - T1_c)/R_batt_int) / (0.8 * M_cell * Cp_core)
    dT1_s = ((T1_c - T1_s)/R_batt_int + (T1_p1 - T1_s)/R_bp) / (0.2 * M_cell * Cp_case)
    dT1_p1 = ((T1_s - T1_p1)/R_bp + (T1_p2 - T1_p1)/R_pp) / (M_pcm1 * Cp_1)
    dT1_p2 = ((T1_p1 - T1_p2)/R_pp + (T_f - T1_p2)/R_pe) / (M_pcm2 * Cp_2) # Dumps to T_f

    dT2_c = (Q_gen2 + (T2_s - T2_c)/R_batt_int) / (0.8 * M_cell * Cp_core)
    dT2_s = ((T2_c - T2_s)/R_batt_int + (T2_p1 - T2_s)/R_bp) / (0.2 * M_cell * Cp_case)
    dT2_p1 = ((T2_s - T2_p1)/R_bp + (T2_p2 - T2_p1)/R_pp) / (M_pcm1 * Cp_3)
    dT2_p2 = ((T2_p1 - T2_p2)/R_pp + (T_f - T2_p2)/R_pe) / (M_pcm2 * Cp_4) # Dumps to T_f

    # Merged Fluid Energy Balance
    T_inlet = 25.0
    Q_bat1_to_f = (T1_p2 - T_f) / R_pe
    Q_bat2_to_f = (T2_p2 - T_f) / R_pe
    Q_flow = M_dot * Cp_fluid * (T_inlet - T_f)
    
    dT_f = (Q_bat1_to_f + Q_bat2_to_f + Q_flow) / (M_fluid * Cp_fluid)

    return [dT1_c, dT1_s, dT1_p1, dT1_p2, dT2_c, dT2_s, dT2_p1, dT2_p2, dT_f]

# ==========================================
# 3. RUN SIMULATION & EXTRACT DATA
# ==========================================
duration = cycle_len * 10
sol = solve_ivp(system_dynamics, [0, duration], [25.0]*9, method='RK45', 
                t_eval=np.linspace(0, duration, 2000))

T1_core, T2_core = sol.y[0], sol.y[4]
T_f = sol.y[8]
t_hours = sol.t / 3600

lf1_inner = np.array([get_liquid_fraction(y) for y in sol.y[2]]) 
lf1_outer = np.array([get_liquid_fraction(y) for y in sol.y[3]]) 
lf2_inner = np.array([get_liquid_fraction(y) for y in sol.y[6]]) 
lf2_outer = np.array([get_liquid_fraction(y) for y in sol.y[7]]) 

# Heat entering the fluid from each battery
Q_bat1_to_fluid = (sol.y[3] - T_f) / R_pe
Q_bat2_to_fluid = (sol.y[7] - T_f) / R_pe

# Dynamic Heat Generation
Q_gen1_plot = []
Q_gen2_plot = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    Q_gen1_plot.append(get_heat_gen(t_val, T1_core[i]) * (1.05 ** int(t_val // cycle_len)))
    Q_gen2_plot.append(get_heat_gen(t_val, T2_core[i]))

# ==========================================
# 4. PLOTTING
# ==========================================
fig, axs = plt.subplots(3, 2, figsize=(16, 15))

# ROW 1, COL 1: Heat Variance
ax = axs[0, 0]
ax.plot(t_hours, Q_gen1_plot, 'r-', linewidth=1.5, label='Bat 1 Heat (Fault + Temp Dependent)')
ax.plot(t_hours, Q_gen2_plot, 'b--', linewidth=1.5, label='Bat 2 Heat (Temp Dependent Only)')
ax.set_title('(A) Dynamic Heat Generation Variance')
ax.set_ylabel('Generated Heat (Watts)')
ax.fill_between(t_hours, Q_gen2_plot, Q_gen1_plot, color='red', alpha=0.2)
ax.grid(True, alpha=0.3)
ax.legend()

# ROW 1, COL 2: Core Temperatures
ax = axs[0, 1]
ax.plot(t_hours, T1_core, 'r-', linewidth=1.5, label='Bat 1 Core')
ax.plot(t_hours, T2_core, 'b-', linewidth=1.5, label='Bat 2 Core')
ax.axhline(y=45, color='k', linestyle='--', label='Danger Zone (45°C)')
ax.set_title('(B) Battery Core Temperatures')
ax.set_ylabel('Temperature (°C)')
ax.grid(True, alpha=0.3)
ax.legend()

# ROW 2, COL 1: BATTERY 1 PCM 
ax = axs[1, 0]
ax.plot(t_hours, lf1_inner, 'r-', linewidth=2, label='Bat 1 Inner PCM')
ax.plot(t_hours, lf1_outer, 'r--', linewidth=2, label='Bat 1 Outer PCM')
ax.set_title('(C) Faulty Battery PCM Layers')
ax.set_ylabel('Liquid Fraction')
ax.grid(True, alpha=0.3)
ax.legend()

# ROW 2, COL 2: BATTERY 2 PCM
ax = axs[1, 1]
ax.plot(t_hours, lf2_inner, 'b-', linewidth=2, label='Bat 2 Inner PCM')
ax.plot(t_hours, lf2_outer, 'b--', linewidth=2, label='Bat 2 Outer PCM')
ax.set_title('(D) Healthy Battery PCM Layers')
ax.set_ylabel('Liquid Fraction')
ax.grid(True, alpha=0.3)
ax.legend()

# ROW 3, COL 1: Bulk Fluid Temperature
ax = axs[2, 0]
ax.plot(t_hours, T_f, 'c-', linewidth=2, label='Bulk Fluid Temp (T_f)')
ax.set_title('(E) Single Bulk Fluid Temperature')
ax.set_ylabel('Fluid Temp (°C)')
ax.set_xlabel('Time (Hours)')
ax.grid(True, alpha=0.3)
ax.legend()

# ROW 3, COL 2: Thermal Propagation (Heat to Fluid)
ax = axs[2, 1]
ax.plot(t_hours, Q_bat1_to_fluid, 'r-', linewidth=2, label='Heat: Bat 1 -> Fluid')
ax.plot(t_hours, Q_bat2_to_fluid, 'b-', linewidth=2, label='Heat: Bat 2 -> Fluid')
ax.axhline(y=0, color='k', linestyle='-')
ax.fill_between(t_hours, 0, Q_bat2_to_fluid, where=(Q_bat2_to_fluid < 0), color='red', alpha=0.3, label='Reversed Heat (Fluid cooks Bat 2)')
ax.set_title('(F) Thermal Propagation (Heat Exchange with Fluid)')
ax.set_ylabel('Heat Transfer (Watts)')
ax.set_xlabel('Time (Hours)')
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.show()