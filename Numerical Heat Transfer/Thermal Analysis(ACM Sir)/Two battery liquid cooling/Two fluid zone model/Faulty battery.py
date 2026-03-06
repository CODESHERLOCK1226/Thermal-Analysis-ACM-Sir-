import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# 1. PARAMETERS & GEOMETRY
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

# Channel Geometry & Flow
Flow_rate_LPM = 0.005  
M_dot = (Flow_rate_LPM / 60000.0) * Rho_fluid 
Gap_width = 0.004  # 4mm cooling channel gap
Area_flow = Gap_width * H_cell 
M_fluid_total = Area_flow * L_cell * Rho_fluid

# 2-Node Fluid Parameters
M_dot_half = M_dot / 2.0  
M_fluid_half = M_fluid_total / 2.0
h_mix = 1e4
R_mix = 1.0 / (h_mix * Area_face)

Capacity_Ah = 40.0
I_disch_base = 1.5 * Capacity_Ah  # 40A discharge (1C)
I_chg_base = 0.5 * Capacity_Ah    # 20A charge (0.5C)
t_disch = 1200; t_rest = 600; t_chg = 3600
cycle_len = t_disch + t_rest + t_chg + t_rest

# BLASIUS FLAT PLATE CONVECTION
Velocity = M_dot / (Rho_fluid * Area_flow)
Re_L = (Rho_fluid * Velocity * L_cell) / mu_fluid
Pr = (Cp_fluid * mu_fluid) / k_fluid
Nu_L = 0.664 * (Re_L**0.5) * (Pr**(1.0/3.0))
h_conv = (Nu_L * k_fluid) / L_cell

R_batt_int = (W_cell / 4.0) / (k_batt * Area_face)
R_bp = (1.0 / (1000.0 * Area_face)) + ((t_pcm / 4.0) / (k_pcm * Area_face))
R_pp = (t_pcm / 2.0) / (k_pcm * Area_face)
R_pe = ((t_pcm / 4.0) / (k_pcm * Area_face)) + (1.0 / (h_conv * Area_face))

# ==========================================
# 2. PHYSICS FUNCTIONS
# ==========================================
def get_R_elec(T_core):
    """Cubic polynomial for internal resistance"""
    T_calc = min(T_core, 65.0) 
    R_mOhm = 12.407 - 0.5345*T_calc + 0.0134*(T_calc**2) - 0.0001*(T_calc**3)
    return R_mOhm * 1e-3

def get_heat_gen(t, T_core, is_faulty=False):
    """Calculates heat, applying exponential current increase to the faulty battery"""
    R_elec = get_R_elec(T_core)
    current_cycle = int(t // cycle_len)
    
    if is_faulty:
        # Fault exponentially increases the physical current by 5% per cycle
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

def get_liquid_fraction(T):
    Tm = 31.5; dT = 5.0
    u = (2 * gamma * (T - Tm)) / dT
    return (1.0 / np.pi) * (np.arctan(u) + np.pi / 2.0)

# ==========================================
# 3. MODEL: FAULTY (2-NODE FLUID)
# ==========================================
def sys_faulty(t, y):
    # 10 States: 4 for Bat 1, 4 for Bat 2, 2 for Unmerged Fluid Nodes
    T1_c, T1_s, T1_p1, T1_p2, T2_c, T2_s, T2_p1, T2_p2, T_f1, T_f2 = y 

    # Battery 1 has the exponentially increasing current fault
    Q1 = get_heat_gen(t, T1_c, is_faulty=True)
    Q2 = get_heat_gen(t, T2_c, is_faulty=False)
    
    Cp_1, Cp_2 = get_Cp_eff(T1_p1), get_Cp_eff(T1_p2)
    Cp_3, Cp_4 = get_Cp_eff(T2_p1), get_Cp_eff(T2_p2)

    dT1_c = (Q1 + (T1_s - T1_c)/R_batt_int) / (0.8 * M_cell * Cp_core)
    dT1_s = ((T1_c - T1_s)/R_batt_int + (T1_p1 - T1_s)/R_bp) / (0.2 * M_cell * Cp_case)
    dT1_p1 = ((T1_s - T1_p1)/R_bp + (T1_p2 - T1_p1)/R_pp) / (M_pcm1 * Cp_1)
    dT1_p2 = ((T1_p1 - T1_p2)/R_pp + (T_f1 - T1_p2)/R_pe) / (M_pcm2 * Cp_2)

    dT2_c = (Q2 + (T2_s - T2_c)/R_batt_int) / (0.8 * M_cell * Cp_core)
    dT2_s = ((T2_c - T2_s)/R_batt_int + (T2_p1 - T2_s)/R_bp) / (0.2 * M_cell * Cp_case)
    dT2_p1 = ((T2_s - T2_p1)/R_bp + (T2_p2 - T2_p1)/R_pp) / (M_pcm1 * Cp_3)
    dT2_p2 = ((T2_p1 - T2_p2)/R_pp + (T_f2 - T2_p2)/R_pe) / (M_pcm2 * Cp_4)

    # Unmerged Fluid Nodes with h_mix crossover
    Q_mix = (T_f1 - T_f2) / R_mix 
    dT_f1 = (((T1_p2 - T_f1)/R_pe) - Q_mix + M_dot_half * Cp_fluid * (25.0 - T_f1)) / (M_fluid_half * Cp_fluid)
    dT_f2 = (((T2_p2 - T_f2)/R_pe) + Q_mix + M_dot_half * Cp_fluid * (25.0 - T_f2)) / (M_fluid_half * Cp_fluid)

    return [dT1_c, dT1_s, dT1_p1, dT1_p2, dT2_c, dT2_s, dT2_p1, dT2_p2, dT_f1, dT_f2]

# ==========================================
# 4. RUN SIMULATION
# ==========================================
duration = cycle_len * 7 
t_eval = np.linspace(0, duration, 2000)

sol_F = solve_ivp(sys_faulty, [0, duration], [25.0]*10, method='Radau', t_eval=t_eval)

t_hours = sol_F.t / 3600

# Re-calculate arrays for plotting
Q1_F, Q2_F = [], []
for i in range(len(t_eval)):
    Q1_F.append(get_heat_gen(sol_F.t[i], sol_F.y[0][i], is_faulty=True))
    Q2_F.append(get_heat_gen(sol_F.t[i], sol_F.y[4][i], is_faulty=False))

lf1_F = np.array([get_liquid_fraction(y) for y in sol_F.y[2]])
lf2_F = np.array([get_liquid_fraction(y) for y in sol_F.y[6]])

# ==========================================
# 5. DASHBOARD PLOTTING
# ==========================================
plt.figure(figsize=(14, 9))
plt.suptitle('FAULTY CASE (2-Node Fluid, Bat 1 Exponential Fault)', fontsize=16, fontweight='bold', color='darkred')

# --- Plot 1: Core Temperatures ---
plt.subplot(2, 2, 1)
plt.plot(t_hours, sol_F.y[0], 'r-', linewidth=2, label='Bat 1 Core (Faulty)')
plt.plot(t_hours, sol_F.y[4], 'b-', linewidth=2, label='Bat 2 Core (Healthy)')
plt.title('Core Temperatures', fontweight='bold')
plt.ylabel('Temperature (°C)'); plt.grid(True, alpha=0.3); plt.legend(loc='upper left')

# --- Plot 2: Fluid Temperatures ---
plt.subplot(2, 2, 2)
plt.plot(t_hours, sol_F.y[8], 'r-', linewidth=2, label='Fluid 1 (Touches Bat 1)')
plt.plot(t_hours, sol_F.y[9], 'b-', linewidth=2, label='Fluid 2 (Touches Bat 2)')
plt.title('Fluid Temperatures (Unmerged Boundary Layers)', fontweight='bold')
plt.ylabel('Temperature (°C)'); plt.grid(True, alpha=0.3); plt.legend(loc='upper left')

# --- Plot 3: Heat Generation ---
plt.subplot(2, 2, 3)
plt.plot(t_hours, Q1_F, 'r-', linewidth=2, label='Bat 1 Heat Gen (Compounding)')
plt.plot(t_hours, Q2_F, 'b-', linewidth=2, label='Bat 2 Heat Gen (Normal)')
plt.title('Heat Generation', fontweight='bold')
plt.ylabel('Heat (Watts)'); plt.xlabel('Time (Hours)'); plt.grid(True, alpha=0.3); plt.legend(loc='upper left')

# --- Plot 4: PCM Melt Fraction ---
plt.subplot(2, 2, 4)
plt.plot(t_hours, lf1_F, 'r-', linewidth=2, label='Bat 1 PCM (Inner)')
plt.plot(t_hours, lf2_F, 'b-', linewidth=2, label='Bat 2 PCM (Inner)')
plt.title('PCM Melt Fraction', fontweight='bold')
plt.ylabel('Liquid Fraction'); plt.xlabel('Time (Hours)'); plt.grid(True, alpha=0.3); plt.legend(loc='upper left')

plt.tight_layout(); plt.subplots_adjust(top=0.92)
plt.show()