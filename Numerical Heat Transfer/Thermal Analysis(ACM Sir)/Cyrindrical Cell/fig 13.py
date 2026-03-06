import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.lines import Line2D

# ==========================================
# 1. FIXED PARAMETERS (Defaults)
# ==========================================
# Geometry & Mass
H_cell = 0.0709 # Cell Height 
D_cell = 0.0217 # Cell Diameter
R_cell = D_cell / 2.0 # Cell Mass
R_core_ratio = 0.92 
M_cell = 0.069
Capacity_Ah = 4.0

# Thermal Properties (Added Cp_cell here)
Cp_cell = 1048.0          # <--- THIS WAS MISSING
k_batt = 1.19             # Radial Conductivity

# PCM Defaults
e_pcm = 0.006
k_pcm = 0.2
rho_pcm = 860.0
Cp_pcm_base = 1500.0
L_fusion = 198050.0
T_solidus = 29.0
T_liquidus = 34.0
gamma = 3.1
h_bp = 50.0 
T_amb = 27.0

# Electrical (Tuned for ~35C peak)
R_elec = 0.005
I_disch = 3.0 * Capacity_Ah
I_chg = 1.0 * Capacity_Ah

# Time
t_disch = 1200
t_rest = 600
t_chg = 3600
cycle_len = t_disch + t_rest + t_chg + t_rest

# PARAMETRIC VARIABLE: Ambient Convection Coeff (h)
h_values = [5, 28.75, 52.5, 76.25, 100]
colors = ['black', 'blue', 'red', 'lime', 'orange']

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def get_current_heat(t):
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

# ==========================================
# 3. SIMULATION LOOP
# ==========================================
results = {}
print("Simulating Effect of Ambient Convection (Figure 13)...")

# Constant Geometry/Mass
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

# Constant Resistances (Internal)
R_int = np.log(1/R_core_ratio) / (2 * np.pi * H_cell * k_batt)
R_bp = 1.0 / (h_bp * 2*np.pi*R_cell*H_cell)
R_pp = np.log(R_pcm_outer/R_ip) / (2*np.pi*H_cell*k_pcm)

for h in h_values:
    # Recalculate R_pe (PCM to Environment) based on parametric 'h'
    R_pe = 1.0 / (h * 2*np.pi*R_pcm_outer*H_cell)

    def system_dynamics(t, y):
        Tc, Ts, Tp1, Tp2 = y
        Q = get_current_heat(t)
        Cp1 = get_Cp_eff(Tp1)
        Cp2 = get_Cp_eff(Tp2)
        
        # Now Cp_cell is correctly defined
        dTc = (Q + (Ts - Tc)/R_int) / (m_c * Cp_cell)
        dTs = ((Tc - Ts)/R_int + (Tp1 - Ts)/R_bp) / (m_s * Cp_cell)
        dTp1 = ((Ts - Tp1)/R_bp + (Tp2 - Tp1)/R_pp) / (m_p1 * Cp1)
        dTp2 = ((Tp1 - Tp2)/R_pp + (T_amb - Tp2)/R_pe) / (m_p2 * Cp2)
        return [dTc, dTs, dTp1, dTp2]

    # Run Solver
    sol = solve_ivp(system_dynamics, [0, 16500], [T_amb]*4, method='RK45', 
                    t_eval=np.linspace(0, 16500, 800))
    
    lf = (get_liquid_fraction(sol.y[2]) + get_liquid_fraction(sol.y[3])) / 2.0
    results[h] = {
        't': sol.t, 'Tc': sol.y[0], 'Ts': sol.y[1],
        'Tp1': sol.y[2], 'Tp2': sol.y[3], 'LF': lf,
        'Max_Batt': np.max(sol.y[0]), 'Max_PCM': np.max(sol.y[2])
    }

# ==========================================
# 4. PLOTTING (Replica of Figure 13)
# ==========================================
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# --- Graph (a): Battery Temps ---
ax = axs[0, 0]
for i, h in enumerate(h_values):
    ax.plot(results[h]['t'], results[h]['Tc'], color=colors[i], linestyle='-', linewidth=1.5,
            label=f'h={h}' if i==0 else "")
    ax.plot(results[h]['t'], results[h]['Ts'], color=colors[i], linestyle='--', 
            marker='^', markevery=60, markersize=4)
ax.set_title('(a) Battery Core & Surface Temp')
ax.set_ylabel('Temperature (°C)')
ax.set_xlabel('Time (s)')
ax.set_ylim(27, 35)
ax.grid(True, alpha=0.3)
custom_lines = [Line2D([0], [0], color=c, lw=2) for c in colors]
ax.legend(custom_lines, [f'h={val} (W/m².K)' for val in h_values], loc='upper right', fontsize='small')

# --- Graph (b): PCM Temps ---
ax = axs[0, 1]
for i, h in enumerate(h_values):
    ax.plot(results[h]['t'], results[h]['Tp1'], color=colors[i], linestyle='-', linewidth=1.5)
    ax.plot(results[h]['t'], results[h]['Tp2'], color=colors[i], linestyle='--', 
            marker='o', markevery=60, markersize=4)
ax.set_title('(b) PCM Inner & Outer Temp')
ax.set_ylabel('Temperature (°C)')
ax.set_xlabel('Time (s)')
ax.set_ylim(27, 32)
ax.grid(True, alpha=0.3)
ax.legend(custom_lines, [f'h={val}' for val in h_values], loc='upper right', fontsize='small')

# --- Graph (c): Liquid Fraction ---
ax = axs[1, 0]
for i, h in enumerate(h_values):
    ax.plot(results[h]['t'], results[h]['LF'], color=colors[i], 
            marker='d', markevery=60, markersize=4, label=f'h={h}')
ax.set_title('(c) Global Liquid Fraction')
ax.set_ylabel('Liquid Fraction')
ax.set_xlabel('Time (s)')
ax.grid(True, alpha=0.3)
ax.legend(loc='upper left', fontsize='small')

# --- Graph (d): Max Temps vs Convection ---
ax = axs[1, 1]
max_batt = [results[h]['Max_Batt'] for h in h_values]
max_pcm = [results[h]['Max_PCM'] for h in h_values]
diff = [b - p for b, p in zip(max_batt, max_pcm)]

ax.plot(h_values, max_batt, 'ks-', label='Battery Max Temp')
ax.plot(h_values, max_pcm, 'bo-', label='PCM Max Temp')
ax.plot(h_values, diff, 'g^-', label='Temp Difference')

ax.set_title('(d) Max Temperatures')
ax.set_xlabel('Ambient Convective Coeff (W/m².K)')
ax.set_ylabel('Temperature (°C)')
ax.set_ylim(0, 36)
ax.grid(True, alpha=0.3)
ax.legend(loc='center right')

plt.tight_layout()
plt.show()