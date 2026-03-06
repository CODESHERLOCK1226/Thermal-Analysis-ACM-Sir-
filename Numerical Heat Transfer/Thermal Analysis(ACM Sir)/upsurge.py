import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# 1. PARAMETERS
# ==========================================
# Geometry & Mass
W_cell, H_cell, t_cell = 0.125, 0.195, 0.007
rho_batt = 2600.0   
M_cell = rho_batt * (W_cell * H_cell * t_cell) 
Cp_cell = 1048.0
k_batt_transverse = 1.0     

# PCM & Gap
t_pcm = 0.006               
k_pcm = 0.2                 
rho_pcm = 860.0             
Cp_pcm_base = 1500.0
L_fusion = 198050.0      
T_solidus, T_liquidus = 29.0, 34.0
T_melting_avg = (T_solidus + T_liquidus) / 2.0
gamma = 3.1
Gap_dist = 0.100  # 100 mm Gap

# Cooling
h_conv_edge = 10.0
T_amb = 27.0
epsilon_pcm = 0.90
epsilon_batt = 0.60
sigma = 5.67e-8

# Electrical
R_elec = 0.002              
Capacity_Ah = 20.0
I_disch = 3.0 * Capacity_Ah 
I_chg = 1.0 * Capacity_Ah   
cycle_len = 1200 + 600 + 3600 + 600
t_disch = 1200

# MALFUNCTION PARAMETERS (Middle Cell Fails)
t_fail_start = 4000.0   
t_fail_duration = 60.0  
Q_short_circuit = 1000.0 

# ==========================================
# 2. PHYSICS SETUP
# ==========================================
F_12 = 0.30 
F_13 = 1.0 - F_12 

A_face_pcm = H_cell * W_cell 
A_edges_bare = 2 * (H_cell * t_cell) + 2 * (W_cell * t_cell)
V_pcm_faces = 2 * (A_face_pcm * t_pcm) 
m_p_node = (rho_pcm * V_pcm_faces) / 2.0 
A_cond_face = H_cell * W_cell

R_pp = (t_pcm/2.0) / (k_pcm * A_cond_face * 2)
R_bp_face = 1.0 / (50.0 * A_cond_face * 2)
R_int_face = (t_cell/4.0) / (k_batt_transverse * A_cond_face)

def get_heat(t, cell_idx):
    if cell_idx == 1: # Cell 2 (Middle - Failing)
        if t_fail_start <= t < (t_fail_start + t_fail_duration):
            return Q_short_circuit
        if t > (t_fail_start + t_fail_duration):
            return 0.0 
    
    t_mod = t % cycle_len
    if t_mod < t_disch: return R_elec * (I_disch**2)
    elif t_mod < (t_disch + 600): return 0.0
    elif t_mod < (t_disch + 600 + 3600): return R_elec * (I_chg**2)
    else: return 0.0

def get_Cp_eff(T):
    Tm = 31.5; dT = 5.0
    u = (2*gamma*(T-Tm))/dT
    df_dT = (2*gamma/dT)*(1/np.pi)*(1/(1+u**2))
    return Cp_pcm_base + (L_fusion * df_dT)

def solve_3zone(T1, T2):
    Eb1 = sigma * (T1+273.15)**4
    Eb2 = sigma * (T2+273.15)**4
    Eb3 = sigma * (T_amb+273.15)**4
    R_s = (1-epsilon_pcm)/(epsilon_pcm*A_face_pcm)
    R_12 = 1.0/(A_face_pcm * F_12)
    R_13 = 1.0/(A_face_pcm * F_13)
    G_sum = (1/R_s) + (1/R_12) + (1/R_13)
    G_cross = 1/R_12
    A_mat = [[G_sum, -G_cross], [-G_cross, G_sum]]
    B_vec = [(Eb1/R_s + Eb3/R_13), (Eb2/R_s + Eb3/R_13)]
    try:
        J = np.linalg.solve(A_mat, B_vec)
        return (Eb1 - J[0])/R_s, (Eb2 - J[1])/R_s
    except: return 0,0

def calc_free(T):
    return sigma * epsilon_pcm * A_face_pcm * ((T+273.15)**4 - (T_amb+273.15)**4)

def calc_edge(T):
    rad = sigma * epsilon_batt * A_edges_bare * ((T+273.15)**4 - (T_amb+273.15)**4)
    conv = h_conv_edge * A_edges_bare * (T - T_amb)
    return rad + conv

# ==========================================
# 3. SOLVER
# ==========================================
def dynamics(t, y):
    Tp2_1, Tp2_2, Tp2_3 = y[3], y[7], y[11]
    Ts_1, Ts_2, Ts_3 = y[1], y[5], y[9]
    
    Q_gap1_R, Q_gap2_L = solve_3zone(Tp2_1, Tp2_2)
    Q_gap2_R, Q_gap3_L = solve_3zone(Tp2_2, Tp2_3)
    
    Q_out_pcm = [
        calc_free(Tp2_1) + Q_gap1_R,
        Q_gap2_L + Q_gap2_R,
        calc_free(Tp2_3) + Q_gap3_L
    ]
    Q_edge = [calc_edge(Ts_1), calc_edge(Ts_2), calc_edge(Ts_3)]
    
    dydt = []
    for i in range(3):
        Q_gen = get_heat(t, i) 
        idx = i*4
        Tc, Ts, Tp1, Tp2 = y[idx:idx+4]
        Cp1, Cp2 = get_Cp_eff(Tp1), get_Cp_eff(Tp2)
        
        dTc = (Q_gen + (Ts - Tc)/R_int_face) / (M_cell * Cp_cell)
        dTs = ((Tc - Ts)/R_int_face - (Ts - Tp1)/R_bp_face - Q_edge[i]) / (M_cell * Cp_cell)
        dTp1 = ((Ts - Tp1)/R_bp_face + (Tp2 - Tp1)/R_pp) / (m_p_node * Cp1)
        dTp2 = ((Tp1 - Tp2)/R_pp - Q_out_pcm[i]) / (m_p_node * Cp2)
        dydt.extend([dTc, dTs, dTp1, dTp2])
    return dydt

sol = solve_ivp(dynamics, [0, 6000], [T_amb]*12, method='RK45', t_eval=np.linspace(0, 6000, 1000))

# ==========================================
# 4. DETAILED PLOTTING
# ==========================================
fig, axs = plt.subplots(3, 1, figsize=(10, 15))

# Plot 1: Battery Core Temperatures
ax = axs[0]
ax.plot(sol.t, sol.y[4], 'r-', linewidth=2.5, label='Cell 2 (FAILING)')
ax.plot(sol.t, sol.y[0], 'b-', linewidth=1.5, label='Cell 1 (Left Neighbor)')
ax.plot(sol.t, sol.y[8], 'g--', linewidth=1.5, label='Cell 3 (Right Neighbor)')
ax.axhline(y=T_melting_avg, color='orange', linestyle=':', label='PCM Melting Range (~31.5°C)')
ax.set_title('Battery Core Temperatures (Middle Cell Failure)')
ax.set_ylabel('Temperature (°C)')
ax.legend()
ax.grid(True, alpha=0.3)
ax.annotate('Failure @ 4000s', xy=(4000, 40), xytext=(4200, 80), arrowprops=dict(facecolor='black', shrink=0.05))

# Plot 2: PCM Inner Temperatures (Interface with Battery)
ax = axs[1]
ax.plot(sol.t, sol.y[6], 'r-', linewidth=2.5, label='PCM Inner 2 (FAILING)')
ax.plot(sol.t, sol.y[2], 'b-', linewidth=1.5, label='PCM Inner 1 (Left)')
ax.plot(sol.t, sol.y[10], 'g--', linewidth=1.5, label='PCM Inner 3 (Right)')
ax.axhline(y=T_melting_avg, color='orange', linestyle=':', label='Melting Point')
ax.set_title('PCM Inner Temperatures (Battery Interface)')
ax.set_ylabel('Temperature (°C)')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: PCM Outer Temperatures (Interface with Gap)
ax = axs[2]
ax.plot(sol.t, sol.y[7], 'r-', linewidth=2.5, label='PCM Outer 2 (FAILING)')
ax.plot(sol.t, sol.y[3], 'b-', linewidth=1.5, label='PCM Outer 1 (Left)')
ax.plot(sol.t, sol.y[11], 'g--', linewidth=1.5, label='PCM Outer 3 (Right)')
ax.axhline(y=T_melting_avg, color='orange', linestyle=':', label='Melting Point')
ax.set_title('PCM Outer Temperatures (Gap Interface)')
ax.set_ylabel('Temperature (°C)')
ax.set_xlabel('Time (s)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()