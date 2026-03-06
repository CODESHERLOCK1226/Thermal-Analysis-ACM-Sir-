import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.lines import Line2D

# ==========================================
# 1. FIXED PARAMETERS (Defaults)
# ==========================================
# Base Reference: 21700 Cell
Ref_Name = '21700'
Ref_D = 0.021
Ref_H = 0.070
Ref_Vol = np.pi * (Ref_D/2)**2 * Ref_H
Ref_Mass = 0.069
Ref_Cap = 4.0
Ref_R_elec = 0.005 # 5 mOhm

# Thermal Properties
Cp_cell = 1048.0
k_batt = 1.19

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
h_amb = 5.0
T_amb = 27.0

# Time
t_disch = 1200
t_rest = 600
t_chg = 3600
cycle_len = t_disch + t_rest + t_chg + t_rest

# PARAMETRIC VARIABLE: Cell Types
# Format: Name: (Diameter_m, Height_m)
cell_types = {
    '18650': (0.018, 0.065),
    '21700': (0.021, 0.070),
    '25700': (0.025, 0.070),
    '30700': (0.030, 0.070),
    '4680':  (0.046, 0.080)
}
cell_names = ['18650', '21700', '25700', '30700', '4680']
colors = ['black', 'blue', 'red', 'lime', 'orange']

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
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
lsa_ratios = [] # For plot (d)

print("Simulating Effect of Cell Size/Geometry (Figure 12)...")

for name in cell_names:
    D, H = cell_types[name]
    R = D / 2.0
    
    # Scaling Laws (Relative to Reference 21700)
    Vol = np.pi * R**2 * H
    Ratio = Vol / Ref_Vol
    
    # 1. Scale Mass and Capacity with Volume
    M_curr = Ref_Mass * Ratio
    Cap_curr = Ref_Cap * Ratio
    
    # 2. Scale Resistance (Inversely with Vol, approx)
    # Larger cell = more parallel paths = lower resistance
    R_elec_curr = Ref_R_elec / Ratio
    
    # 3. Calculate Current (3C / 1C)
    I_disch = 3.0 * Cap_curr
    I_chg = 1.0 * Cap_curr
    
    # 4. Geometry & PCM
    R_core = 0.92 * R
    R_pcm_outer = R + e_pcm
    R_ip = R + e_pcm/2.0
    
    V_core = np.pi * R_core**2 * H
    V_total = np.pi * R**2 * H
    V_shell = V_total - V_core
    V_pcm_total = np.pi * (R_pcm_outer**2 - R**2) * H
    
    rho_cell = M_curr / V_total
    m_c = rho_cell * V_core
    m_s = rho_cell * V_shell
    m_p1 = (rho_pcm * V_pcm_total) / 2.0
    m_p2 = (rho_pcm * V_pcm_total) / 2.0
    
    # 5. Resistances
    R_int = np.log(1/0.92) / (2 * np.pi * H * k_batt)
    R_bp = 1.0 / (h_bp * 2*np.pi*R*H)
    R_pp = np.log(R_pcm_outer/R_ip) / (2*np.pi*H*k_pcm)
    R_pe = 1.0 / (h_amb * 2*np.pi*R_pcm_outer*H)
    
    # Store LSA Ratio for Plot D
    # LSA = 2*pi*R*H, Vol = pi*R^2*H -> Ratio = 2/R
    lsa_ratios.append(2.0 / R / 1000.0) # Convert to mm^-1

    # Heat Gen Function (Closure)
    def get_heat(t):
        t_mod = t % cycle_len
        if t_mod < t_disch: return R_elec_curr * (I_disch**2)
        elif t_mod < (t_disch + t_rest): return 0.0
        elif t_mod < (t_disch + t_rest + t_chg): return R_elec_curr * (I_chg**2)
        else: return 0.0

    def system_dynamics(t, y):
        Tc, Ts, Tp1, Tp2 = y
        Q = get_heat(t)
        Cp1 = get_Cp_eff(Tp1)
        Cp2 = get_Cp_eff(Tp2)
        
        dTc = (Q + (Ts - Tc)/R_int) / (m_c * Cp_cell)
        dTs = ((Tc - Ts)/R_int + (Tp1 - Ts)/R_bp) / (m_s * Cp_cell)
        dTp1 = ((Ts - Tp1)/R_bp + (Tp2 - Tp1)/R_pp) / (m_p1 * Cp1)
        dTp2 = ((Tp1 - Tp2)/R_pp + (T_amb - Tp2)/R_pe) / (m_p2 * Cp2)
        return [dTc, dTs, dTp1, dTp2]

    sol = solve_ivp(system_dynamics, [0, 16500], [T_amb]*4, method='RK45', 
                    t_eval=np.linspace(0, 16500, 800))
    
    lf = (get_liquid_fraction(sol.y[2]) + get_liquid_fraction(sol.y[3])) / 2.0
    results[name] = {
        't': sol.t, 'Tc': sol.y[0], 'Ts': sol.y[1],
        'Tp1': sol.y[2], 'Tp2': sol.y[3], 'LF': lf,
        'Max_Batt': np.max(sol.y[0]), 'Max_PCM': np.max(sol.y[2])
    }

# ==========================================
# 4. PLOTTING (Replica of Figure 12)
# ==========================================
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# --- Graph (a): Battery Temps ---
ax = axs[0, 0]
for i, name in enumerate(cell_names):
    ax.plot(results[name]['t'], results[name]['Tc'], color=colors[i], linestyle='-', linewidth=1.5,
            label=name if i==0 else "")
    ax.plot(results[name]['t'], results[name]['Ts'], color=colors[i], linestyle='--', 
            marker='^', markevery=60, markersize=4)
ax.set_title('(a) Battery Core & Surface Temp')
ax.set_ylabel('Temperature (°C)')
ax.set_xlabel('Time (s)')
ax.set_ylim(27, 40)
ax.grid(True, alpha=0.3)
custom_lines = [Line2D([0], [0], color=c, lw=2) for c in colors]
ax.legend(custom_lines, cell_names, loc='upper left', fontsize='small', title="Cell Type")

# --- Graph (b): PCM Temps ---
ax = axs[0, 1]
for i, name in enumerate(cell_names):
    ax.plot(results[name]['t'], results[name]['Tp1'], color=colors[i], linestyle='-', linewidth=1.5)
    ax.plot(results[name]['t'], results[name]['Tp2'], color=colors[i], linestyle='--', 
            marker='o', markevery=60, markersize=4)
ax.set_title('(b) PCM Inner & Outer Temp')
ax.set_ylabel('Temperature (°C)')
ax.set_xlabel('Time (s)')
ax.set_ylim(27, 35)
ax.grid(True, alpha=0.3)
ax.legend(custom_lines, cell_names, loc='upper left', fontsize='small')

# --- Graph (c): Liquid Fraction ---
ax = axs[1, 0]
for i, name in enumerate(cell_names):
    ax.plot(results[name]['t'], results[name]['LF'], color=colors[i], 
            marker='d', markevery=60, markersize=4, label=name)
ax.set_title('(c) Global Liquid Fraction')
ax.set_ylabel('Liquid Fraction')
ax.set_xlabel('Time (s)')
ax.grid(True, alpha=0.3)
ax.legend(loc='upper left', fontsize='small')

# --- Graph (d): Max Temps vs LSA Ratio ---
ax = axs[1, 1]
max_batt = [results[n]['Max_Batt'] for n in cell_names]
max_pcm = [results[n]['Max_PCM'] for n in cell_names]
diff = [b - p for b, p in zip(max_batt, max_pcm)]

# Note: The graph plots vs LSA ratio, so we align x-axis accordingly
# 18650 is highest ratio (0.22), 4680 is lowest (0.09)
# We sort points by ratio for clean line plotting
sorted_indices = np.argsort(lsa_ratios)
x_sorted = np.array(lsa_ratios)[sorted_indices]
batt_sorted = np.array(max_batt)[sorted_indices]
pcm_sorted = np.array(max_pcm)[sorted_indices]
diff_sorted = np.array(diff)[sorted_indices]

ax.plot(x_sorted, batt_sorted, 'ks-', label='Battery Max Temp')
ax.plot(x_sorted, pcm_sorted, 'bo-', label='PCM Max Temp')
ax.plot(x_sorted, diff_sorted, 'g^-', label='Temp Difference')

ax.set_title('(d) Max Temps vs Geometric Ratio')
ax.set_xlabel('LSA to Cell Volume Ratio (mm⁻¹)')
ax.set_ylabel('Temperature (°C)')
ax.set_ylim(0, 40)
ax.grid(True, alpha=0.3)
ax.legend(loc='center right')
# Invert X axis to match the journal style (Large cells on left, Small on right)
# or just keep standard. Journal seems to have low values on left.

plt.tight_layout()
plt.show()