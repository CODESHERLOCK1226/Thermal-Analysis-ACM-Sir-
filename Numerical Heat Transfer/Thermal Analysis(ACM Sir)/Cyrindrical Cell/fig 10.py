import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.lines import Line2D

# ==========================================
# 1. FIXED PARAMETERS (Table 3 Defaults)
# ==========================================
# Battery (21700)
H_cell = 0.0709
D_cell = 0.0217
R_cell = D_cell / 2.0
M_cell = 0.069
Cp_cell = 1048.0
R_core_ratio = 0.92
Capacity_Ah = 4.0

# PCM (Fixed Default Values)
e_pcm = 0.006            # 6 mm
k_pcm = 0.2
rho_pcm = 860.0          # Fixed Density
Cp_pcm_base = 1500.0
L_fusion = 198050.0
T_solidus = 29.0
T_liquidus = 34.0
gamma = 3.1
h_bp = 50.0
h_amb = 5.0
T_amb = 27.0

# Electrical (Tuned to match ~35C peak)
R_elec = 0.005           # ~5 mOhm
I_disch = 3.0 * Capacity_Ah  # 12 A
I_chg = 1.0 * Capacity_Ah    # 4 A

# Cycle Timings
t_disch = 1200
t_rest = 600
t_chg = 3600
cycle_len = t_disch + t_rest + t_chg + t_rest # 6000s

# PARAMETRIC VARIABLE: Cell Conductivity (lambda)
# Values from Figure 10 Legend
conductivities = [0.1, 1.325, 2.55, 3.775, 5.0]
colors = ['black', 'blue', 'red', 'lime', 'orange']

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def get_current_heat(t):
    t_mod = t % cycle_len
    if t_mod < t_disch:
        I = I_disch
    elif t_mod < (t_disch + t_rest):
        I = 0.0
    elif t_mod < (t_disch + t_rest + t_chg):
        I = I_chg
    else:
        I = 0.0
    return R_elec * (I**2)

def get_Cp_eff(T):
    """Effective Cp using Eq 13"""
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

# ==========================================
# 3. SIMULATION LOOP
# ==========================================
results = {}

print("Simulating Effect of Cell Conductivity (Figure 10)...")

for k_batt in conductivities:
    # --- A. Recalculate Geometry/Mass (Constant) ---
    R_core = R_core_ratio * R_cell
    R_ip = R_cell + (e_pcm / 2.0)
    R_pcm_outer = R_cell + e_pcm
    
    V_core = np.pi * R_core**2 * H_cell
    V_shell = (np.pi * R_cell**2 * H_cell) - V_core
    V_pcm_total = np.pi * (R_pcm_outer**2 - R_cell**2) * H_cell
    
    rho_cell = M_cell / (np.pi * R_cell**2 * H_cell)
    m_c = rho_cell * V_core
    m_s = rho_cell * V_shell
    m_p1 = (rho_pcm * V_pcm_total) / 2.0
    m_p2 = (rho_pcm * V_pcm_total) / 2.0
    
    # --- B. Recalculate Resistances (Dependent on k_batt) ---
    # Eq (4): R_int depends on cell conductivity
    R_int = np.log(1/R_core_ratio) / (2 * np.pi * H_cell * k_batt) 
    
    # Other resistances are constant
    R_bp = 1.0 / (h_bp * 2*np.pi*R_cell*H_cell)
    R_pp = np.log(R_pcm_outer/R_ip) / (2*np.pi*H_cell*k_pcm)
    R_pe = 1.0 / (h_amb * 2*np.pi*R_pcm_outer*H_cell)

    # --- C. Define ODE System ---
    def system_dynamics(t, y):
        Tc, Ts, Tp1, Tp2 = y
        Q = get_current_heat(t)
        Cp1 = get_Cp_eff(Tp1)
        Cp2 = get_Cp_eff(Tp2)
        
        dTc = (Q + (Ts - Tc)/R_int) / (m_c * Cp_cell)
        dTs = ((Tc - Ts)/R_int + (Tp1 - Ts)/R_bp) / (m_s * Cp_cell)
        dTp1 = ((Ts - Tp1)/R_bp + (Tp2 - Tp1)/R_pp) / (m_p1 * Cp1)
        dTp2 = ((Tp1 - Tp2)/R_pp + (T_amb - Tp2)/R_pe) / (m_p2 * Cp2)
        return [dTc, dTs, dTp1, dTp2]

    # --- D. Solve ---
    sol = solve_ivp(system_dynamics, [0, 16500], [T_amb]*4, method='RK45', 
                    t_eval=np.linspace(0, 16500, 800))
    
    lf = (get_liquid_fraction(sol.y[2]) + get_liquid_fraction(sol.y[3])) / 2.0
    results[k_batt] = {
        't': sol.t,
        'Tc': sol.y[0], 'Ts': sol.y[1],
        'Tp1': sol.y[2], 'Tp2': sol.y[3],
        'LF': lf,
        'Max_Batt': np.max(sol.y[0]), # Max Core Temp
        'Max_PCM': np.max(sol.y[2])
    }

# ==========================================
# 4. PLOTTING (Replica of Figure 10)
# ==========================================
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# --- Graph (a): Battery Temperatures ---
ax = axs[0, 0]
for i, k in enumerate(conductivities):
    # Core Temp (Solid)
    ax.plot(results[k]['t'], results[k]['Tc'], color=colors[i], linestyle='-', linewidth=1.5,
            label=f'λ={k}' if i==0 else "")
    # Surface Temp (Dashed + Marker)
    ax.plot(results[k]['t'], results[k]['Ts'], color=colors[i], linestyle='--', 
            marker='o', markevery=60, markersize=4)

ax.set_title('(a) Battery Core & Surface Temp')
ax.set_ylabel('Temperature (°C)')
ax.set_xlabel('Time (s)')
ax.set_ylim(27, 36)
ax.grid(True, alpha=0.3)
# Custom Legend
custom_lines = [Line2D([0], [0], color=c, lw=2) for c in colors]
ax.legend(custom_lines, [f'λ={k} (W/m.K)' for k in conductivities], loc='lower right', fontsize='small')

# --- Graph (b): PCM Temperatures ---
ax = axs[0, 1]
for i, k in enumerate(conductivities):
    # Inner PCM (Solid)
    ax.plot(results[k]['t'], results[k]['Tp1'], color=colors[i], linestyle='-', linewidth=1.5)
    # Outer PCM (Dashed + Marker)
    ax.plot(results[k]['t'], results[k]['Tp2'], color=colors[i], linestyle='--', 
            marker='D', markevery=60, markersize=4)

ax.set_title('(b) PCM Inner & Outer Temp')
ax.set_ylabel('Temperature (°C)')
ax.set_xlabel('Time (s)')
ax.set_ylim(27, 32)
ax.grid(True, alpha=0.3)
ax.legend(custom_lines, [f'λ={k}' for k in conductivities], loc='lower right', fontsize='small')

# --- Graph (c): Liquid Fraction ---
ax = axs[1, 0]
for i, k in enumerate(conductivities):
    ax.plot(results[k]['t'], results[k]['LF'], color=colors[i], 
            marker='d', markevery=60, markersize=4, label=f'λ={k}')

ax.set_title('(c) Global Liquid Fraction')
ax.set_ylabel('Liquid Fraction')
ax.set_xlabel('Time (s)')
ax.grid(True, alpha=0.3)
ax.legend(loc='upper left', fontsize='small')

# --- Graph (d): Max Temps vs Conductivity ---
ax = axs[1, 1]
max_batt = [results[k]['Max_Batt'] for k in conductivities]
max_pcm = [results[k]['Max_PCM'] for k in conductivities]
diff = [b - p for b, p in zip(max_batt, max_pcm)]

ax.plot(conductivities, max_batt, 'ks-', label='Battery Max Temp')
ax.plot(conductivities, max_pcm, 'bo-', label='PCM Max Temp')
ax.plot(conductivities, diff, 'g^-', label='Temp Difference')

ax.set_title('(d) Max Temperatures')
ax.set_xlabel('Battery Thermal Conductivity (W/m.K)')
ax.set_ylabel('Temperature (°C)')
ax.set_ylim(0, 38)
ax.grid(True, alpha=0.3)
ax.legend(loc='center right')

plt.tight_layout()
plt.show()