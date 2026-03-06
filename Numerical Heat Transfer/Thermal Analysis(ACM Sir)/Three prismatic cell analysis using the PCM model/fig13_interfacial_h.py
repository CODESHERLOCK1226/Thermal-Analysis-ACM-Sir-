import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# 1. USER PARAMETERS
# ==========================================
# Dimensions
W_cell = 0.125      
H_cell = 0.195      
t_cell = 0.007      

# Volume & Mass 
V_cell = W_cell * H_cell * t_cell
rho_batt = 2600.0   
M_cell = rho_batt * V_cell  # ~0.44 kg

# Battery Properties
Cp_cell = 1048.0
k_batt_transverse = 1.0     
Capacity_Ah = 20.0          

# PCM Properties
t_pcm = 0.006               
k_pcm = 0.2                 # Fixed k
rho_pcm = 860.0             
Cp_pcm_base = 1500.0
L_fusion = 198050.0      
T_solidus = 29.0
T_liquidus = 34.0
gamma = 3.1
T_amb = 27.0

# Cooling Config (200mm Gap)
Gap_dist = 0.200            
h_conv_edge = 10.0          # Fixed Edge Convection
epsilon_pcm = 0.90
epsilon_batt = 0.60
sigma = 5.67e-8

# Electrical Settings
R_elec = 0.002              
I_disch = 3.0 * Capacity_Ah 
I_chg = 1.0 * Capacity_Ah   

# Cycle Timings
t_disch = 1200   
t_rest = 600     
t_chg = 3600     
cycle_len = t_disch + t_rest + t_chg + t_rest 

# PARAMETRIC SWEEP: Contact Heat Transfer Coefficient (h_contact)
h_contact_values = [50, 200, 500, 1000, 2000]
colors = ['black', 'purple', 'blue', 'orange', 'red']

# ==========================================
# 2. GEOMETRY & PHYSICS SETUP
# ==========================================
# View Factor (Gap=200mm)
F_12 = 0.12        
F_13 = 1.0 - F_12  

# Areas
A_face_pcm = H_cell * W_cell 
A_edges_bare = 2 * (H_cell * t_cell) + 2 * (W_cell * t_cell)
V_pcm_faces = 2 * (A_face_pcm * t_pcm) 

# Mass (Constant)
m_p_node = (rho_pcm * V_pcm_faces) / 2.0 

# Resistances (Constant parts)
A_cond_face = H_cell * W_cell
R_pp = (t_pcm/2.0) / (k_pcm * A_cond_face * 2) # PCM Internal Resistance
R_int_face = (t_cell/4.0) / (k_batt_transverse * A_cond_face)

def get_heat(t):
    t_mod = t % cycle_len
    if t_mod < t_disch: return R_elec * (I_disch**2)
    elif t_mod < (t_disch + t_rest): return 0.0
    elif t_mod < (t_disch + t_rest + t_chg): return R_elec * (I_chg**2)
    else: return 0.0

def get_Cp_eff(T):
    Tm = (T_liquidus + T_solidus) / 2.0
    dT = T_liquidus - T_solidus
    u = (2 * gamma * (T - Tm)) / dT
    df_dT = (2 * gamma / dT) * (1.0 / np.pi) * (1.0 / (1.0 + u**2))
    return Cp_pcm_base + (L_fusion * df_dT)

def get_liquid_fraction(T):
    Tm = (T_liquidus + T_solidus) / 2.0
    dT = T_liquidus - T_solidus
    u = (2 * gamma * (T - Tm)) / dT
    return (1.0 / np.pi) * (np.arctan(u) + np.pi / 2.0)

# Radiation Network Solver
def solve_3zone_enclosure(T1, T2):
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
    except: return 0.0, 0.0

def calc_free_rad_pcm(T):
    return sigma * epsilon_pcm * A_face_pcm * ((T+273.15)**4 - (T_amb+273.15)**4)

def calc_edge_cooling(T):
    Q_rad = sigma * epsilon_batt * A_edges_bare * ((T+273.15)**4 - (T_amb+273.15)**4)
    Q_conv = h_conv_edge * A_edges_bare * (T - T_amb)
    return Q_rad + Q_conv

# ==========================================
# 3. SIMULATION LOOP
# ==========================================
results = {}
print(f"Simulating Contact Resistance Variation...")

for h_contact in h_contact_values:
    # UPDATE RESISTANCE: Battery to PCM
    # R_bp_face = 1 / (h_contact * Area * 2_sides)
    R_bp_face = 1.0 / (h_contact * A_cond_face * 2)
    
    def dynamics(t, y):
        Tp2_1, Tp2_2, Tp2_3 = y[3], y[7], y[11] 
        Ts_1, Ts_2, Ts_3 = y[1], y[5], y[9]    
        
        # Radiation (PCM Faces)
        Q_gap1_R, Q_gap2_L = solve_3zone_enclosure(Tp2_1, Tp2_2)
        Q_gap2_R, Q_gap3_L = solve_3zone_enclosure(Tp2_2, Tp2_3)
        
        Q_free_pcm_1 = calc_free_rad_pcm(Tp2_1)
        Q_free_pcm_3 = calc_free_rad_pcm(Tp2_3)
        
        Q_out_pcm = [
            Q_free_pcm_1 + Q_gap1_R,    
            Q_gap2_L + Q_gap2_R,        
            Q_free_pcm_3 + Q_gap3_L     
        ]
        
        # Edge Cooling (Bare)
        Q_edge_losses = [calc_edge_cooling(Ts_1), calc_edge_cooling(Ts_2), calc_edge_cooling(Ts_3)]
        
        dydt = []
        Q_gen = get_heat(t)
        
        for i in range(3):
            idx = i*4
            Tc, Ts, Tp1, Tp2 = y[idx:idx+4]
            Cp1, Cp2 = get_Cp_eff(Tp1), get_Cp_eff(Tp2)
            
            # Core
            dTc = (Q_gen + (Ts - Tc)/R_int_face) / (M_cell * Cp_cell)
            
            # Surface (This is where Contact Resistance Matters!)
            # Q_to_PCM = (T_surf - T_pcm_in) / R_bp_face
            Q_to_PCM = (Ts - Tp1)/R_bp_face
            
            dTs = ((Tc - Ts)/R_int_face - Q_to_PCM - Q_edge_losses[i]) / (M_cell * Cp_cell) 
            
            # PCM Inner
            dTp1 = (Q_to_PCM + (Tp2 - Tp1)/R_pp) / (m_p_node * Cp1)
            
            # PCM Outer
            dTp2 = ((Tp1 - Tp2)/R_pp - Q_out_pcm[i]) / (m_p_node * Cp2)
            
            dydt.extend([dTc, dTs, dTp1, dTp2])
            
        return dydt

    sol = solve_ivp(dynamics, [0, 16500], [T_amb]*12, method='RK45', 
                    t_eval=np.linspace(0, 16500, 800))
    
    lf = (get_liquid_fraction(sol.y[6]) + get_liquid_fraction(sol.y[7])) / 2.0
    results[h_contact] = {
        't': sol.t, 'Tc': sol.y[4], 'Tp1': sol.y[6], 'LF': lf,
        'Max_Batt': np.max(sol.y[4]), 'Max_PCM': np.max(sol.y[6])
    }

# ==========================================
# 4. PLOTTING
# ==========================================
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# (a) Battery Core Temp
ax = axs[0, 0]
for i, h in enumerate(h_contact_values):
    ax.plot(results[h]['t'], results[h]['Tc'], color=colors[i], label=f'h_cont={h}')
ax.set_title('(a) Battery Core Temp (Contact Variation)')
ax.set_ylabel('Temperature (°C)')
ax.grid(True, alpha=0.3)
ax.legend(fontsize='small')

# (b) PCM Inner Temp
ax = axs[0, 1]
for i, h in enumerate(h_contact_values):
    ax.plot(results[h]['t'], results[h]['Tp1'], color=colors[i], label=f'h_cont={h}')
ax.set_title('(b) PCM Inner Temp (Interface)')
ax.set_ylabel('Temperature (°C)')
ax.grid(True, alpha=0.3)

# (c) Liquid Fraction
ax = axs[1, 0]
for i, h in enumerate(h_contact_values):
    ax.plot(results[h]['t'], results[h]['LF'], color=colors[i], label=f'h_cont={h}')
ax.set_title('(c) PCM Liquid Fraction')
ax.set_ylabel('Liquid Fraction')
ax.grid(True, alpha=0.3)

# (d) Max Temps vs h_contact
ax = axs[1, 1]
max_batt = [results[h]['Max_Batt'] for h in h_contact_values]
max_pcm = [results[h]['Max_PCM'] for h in h_contact_values]
diff = [b - p for b, p in zip(max_batt, max_pcm)]

ax.plot(h_contact_values, max_batt, 'ks-', label='Max Battery')
ax.plot(h_contact_values, max_pcm, 'bo-', label='Max PCM')
ax.plot(h_contact_values, diff, 'g^-', label='Temp Drop (Batt-PCM)')

ax.set_title('(d) Max Temp vs Contact Coefficient')
ax.set_xlabel('Contact Coeff (W/m²K)')
ax.set_ylabel('Temperature (°C)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()