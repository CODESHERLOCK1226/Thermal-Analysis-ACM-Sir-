import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# 1. SIMULATION PARAMETERS
# ==========================================

# --- A. Battery Geometry (Prismatic PHEV2) ---
L_cell = 0.148   # Length [m]
H_cell = 0.091   # Height [m] (Width of flow channel)
W_cell = 0.027   # Thickness [m]
Area_face = L_cell * H_cell  # Heat Transfer Area [m^2]

# --- B. Battery Properties ---
Rho_batt = 2600.0        # Density [kg/m^3]
Vol_cell = L_cell * H_cell * W_cell
M_cell = Rho_batt * Vol_cell  # Mass [kg] ~0.94 kg
Cp_core = 1000.0         # Specific Heat Core [J/kg.K]
Cp_case = 900.0          # Specific Heat Case [J/kg.K]
k_batt_radial = 1.0      # Conductivity [W/m.K]

# --- C. PCM Properties (Bio-PCM) ---
t_pcm_layer = 0.006      # Layer Thickness [m] (6 mm)
k_pcm = 0.2              # Conductivity [W/m.K]
Rho_pcm = 860.0          # Density [kg/m^3]
Cp_pcm_base = 1500.0     # Base Cp [J/kg.K]
L_fusion = 198050.0      # Latent Heat [J/kg]
T_solidus = 29.0         # Melting Start [C]
T_liquidus = 34.0        # Melting End [C]
gamma = 3.1              # Melting Curve Shape Parameter

# PCM Mass Calculations
Vol_pcm = Area_face * t_pcm_layer
M_pcm_total = Vol_pcm * Rho_pcm
M_pcm1 = M_pcm_total / 2.0  # Inner Node Mass
M_pcm2 = M_pcm_total / 2.0  # Outer Node Mass

# --- D. Liquid Cooling System ---
Rho_fluid = 1060.0       # Water-Glycol Density
Cp_fluid = 3300.0        # Specific Heat
k_fluid = 0.4            # Conductivity
mu_fluid = 0.003         # Viscosity [Pa.s]
T_inlet = 25.0           # Inlet Temp [C]

# Flow Rate Setting
Flow_rate_LPM = 2.0      # Liters Per Minute
M_dot = (Flow_rate_LPM / 60000.0) * Rho_fluid  # Mass Flow [kg/s]

# Channel Geometry (Full Surface Flow)
Channel_Gap = 0.004      # 4 mm Gap between PCM layers
Channel_Width = H_cell   # 91 mm Wide (Height of battery)
Area_flow = Channel_Width * Channel_Gap   # Flow Cross-Section
D_hyd = 2.0 * Channel_Gap  # Hydraulic Diameter (approx 2*gap for wide plates)

# Fluid Mass in Channel
Vol_fluid_node = Area_flow * L_cell
M_fluid = Vol_fluid_node * Rho_fluid

# --- E. Cycle & Electrical Load ---
Capacity_Ah = 40.0       # 40 Ah Cell
R_int = 0.0015           # 1.5 mOhm Internal Resistance

# Currents
I_disch = 3.0 * Capacity_Ah  # 120 A (3C)
I_chg = 1.0 * Capacity_Ah    # 40 A (1C)

# Timing (Seconds)
t_disch = 1200   # 20 min
t_rest = 600     # 10 min
t_chg = 3600     # 60 min
cycle_len = t_disch + t_rest + t_chg + t_rest  # 6000s Total

# ==========================================
# 2. THERMAL RESISTANCE & CONVECTION CALCS
# ==========================================

# 1. Battery Internal Resistance (Core to Surface)
R_batt_int = (W_cell / 4.0) / (k_batt_radial * Area_face)

# 2. Contact + PCM Inner Resistance
R_contact = 1.0 / (1000.0 * Area_face) # Thermal Contact Conductance
R_pcm1_cond = (t_pcm_layer / 4.0) / (k_pcm * Area_face)
R_bp = R_contact + R_pcm1_cond

# 3. PCM Inner to Outer Resistance
R_pp = (t_pcm_layer / 2.0) / (k_pcm * Area_face)

# 4. PCM Outer to Fluid Resistance (Conduction + Convection)
R_pcm2_cond = (t_pcm_layer / 4.0) / (k_pcm * Area_face)

# Calculate Convection Coefficient (h)
Velocity = M_dot / (Rho_fluid * Area_flow)
Re = (Rho_fluid * Velocity * D_hyd) / mu_fluid
Pr = (Cp_fluid * mu_fluid) / k_fluid

# Nusselt Number Correlation
if Re < 2300:
    Nu = 4.36  # Laminar Flow (Constant Heat Flux approximation)
    regime = "Laminar"
else:
    Nu = 0.023 * (Re**0.8) * (Pr**0.4) # Turbulent (Dittus-Boelter)
    regime = "Turbulent"

h_conv = (Nu * k_fluid) / D_hyd
R_conv = 1.0 / (h_conv * Area_face)
R_pe = R_pcm2_cond + R_conv

# Print System Stats
print("="*40)
print(f"HYBRID THERMAL MODEL INITIALIZED")
print(f"Flow Rate: {Flow_rate_LPM} LPM")
print(f"Channel:   {Channel_Width*1000:.1f}mm x {Channel_Gap*1000:.1f}mm")
print(f"Velocity:  {Velocity:.3f} m/s")
print(f"Reynolds:  {Re:.0f} ({regime})")
print(f"h_coeff:   {h_conv:.1f} W/m^2.K")
print("="*40)

# ==========================================
# 3. HELPER FUNCTIONS (PHYSICS)
# ==========================================

def get_heat_gen(t):
    """Calculates Heat Generation (Q) based on Cycle Time"""
    t_mod = t % cycle_len
    if t_mod < t_disch:
        return R_int * (I_disch**2)  # Discharge
    elif t_mod < (t_disch + t_rest):
        return 0.0                   # Rest
    elif t_mod < (t_disch + t_rest + t_chg):
        return R_int * (I_chg**2)    # Charge
    else:
        return 0.0                   # Rest

def get_Cp_eff(T):
    """Calculates Effective Heat Capacity (Phase Change)"""
    Tm = (T_liquidus + T_solidus) / 2.0
    dT = T_liquidus - T_solidus
    u = (2 * gamma * (T - Tm)) / dT
    
    # Derivative of Arctan for Latent Heat distribution
    df_dT = (2 * gamma / dT) * (1.0 / np.pi) * (1.0 / (1.0 + u**2))
    
    return Cp_pcm_base + (L_fusion * df_dT)

def get_liquid_fraction(T):
    """Calculates Melt Fraction (0 to 1) for Plotting"""
    Tm = (T_liquidus + T_solidus) / 2.0
    dT = T_liquidus - T_solidus
    u = (2 * gamma * (T - Tm)) / dT
    return (1.0 / np.pi) * (np.arctan(u) + np.pi / 2.0)

# ==========================================
# 4. SYSTEM DYNAMICS (ODE SOLVER)
# ==========================================

def system_dynamics(t, y):
    # Unpack Temperatures (9 States)
    # Bat 1: Core, Surface, PCM_Inner, PCM_Outer
    T1_c, T1_s, T1_p1, T1_p2 = y[0], y[1], y[2], y[3]
    # Bat 2: Core, Surface, PCM_Inner, PCM_Outer
    T2_c, T2_s, T2_p1, T2_p2 = y[4], y[5], y[6], y[7]
    # Fluid: Bulk Temp
    T_f = y[8]

    # 1. Inputs
    Q_gen = get_heat_gen(t)
    
    # 2. Variable Properties
    Cp_1 = get_Cp_eff(T1_p1)
    Cp_2 = get_Cp_eff(T1_p2)
    Cp_3 = get_Cp_eff(T2_p1)
    Cp_4 = get_Cp_eff(T2_p2)

    # 3. Differential Equations (Heat Balance)
    
    # --- BATTERY 1 (Left) ---
    dT1_c = (Q_gen + (T1_s - T1_c)/R_batt_int) / (0.8 * M_cell * Cp_core)
    dT1_s = ((T1_c - T1_s)/R_batt_int + (T1_p1 - T1_s)/R_bp) / (0.2 * M_cell * Cp_case)
    dT1_p1 = ((T1_s - T1_p1)/R_bp + (T1_p2 - T1_p1)/R_pp) / (M_pcm1 * Cp_1)
    dT1_p2 = ((T1_p1 - T1_p2)/R_pp + (T_f - T1_p2)/R_pe) / (M_pcm2 * Cp_2)

    # --- BATTERY 2 (Right) ---
    dT2_c = (Q_gen + (T2_s - T2_c)/R_batt_int) / (0.8 * M_cell * Cp_core)
    dT2_s = ((T2_c - T2_s)/R_batt_int + (T2_p1 - T2_s)/R_bp) / (0.2 * M_cell * Cp_case)
    dT2_p1 = ((T2_s - T2_p1)/R_bp + (T2_p2 - T2_p1)/R_pp) / (M_pcm1 * Cp_3)
    dT2_p2 = ((T2_p1 - T2_p2)/R_pp + (T_f - T2_p2)/R_pe) / (M_pcm2 * Cp_4)

    # --- FLUID NODE ---
    Q_conv_1 = (T1_p2 - T_f) / R_conv  # Heat from Bat 1
    Q_conv_2 = (T2_p2 - T_f) / R_conv  # Heat from Bat 2
    Q_advection = M_dot * Cp_fluid * (T_inlet - T_f) # Heat leaving via flow
    
    dT_f = (Q_conv_1 + Q_conv_2 + Q_advection) / (M_fluid * Cp_fluid)

    return [dT1_c, dT1_s, dT1_p1, dT1_p2, dT2_c, dT2_s, dT2_p1, dT2_p2, dT_f]

# ==========================================
# 5. RUN SIMULATION
# ==========================================
# Run for 3 Full Cycles
duration = cycle_len * 3
t_span = [0, duration]
y_init = [25.0] * 9  # Start everything at 25C

print("Running Simulation...")
sol = solve_ivp(system_dynamics, t_span, y_init, method='RK45', 
                t_eval=np.linspace(0, duration, 1000))
print("Simulation Complete.")

# ==========================================
# 6. PLOTTING RESULTS
# ==========================================
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# Graph A: Temperature Profile
ax = axs[0, 0]
ax.plot(sol.t, sol.y[0], 'r-', linewidth=1.5, label='Core Temp ($T_c$)')
ax.plot(sol.t, sol.y[1], 'm--', linewidth=1.5, label='Surface Temp ($T_s$)')
ax.plot(sol.t, sol.y[3], 'b-', linewidth=1.5, label='PCM Outer ($T_{p2}$)')
ax.plot(sol.t, sol.y[8], 'c:', linewidth=2, label='Coolant ($T_f$)')
ax.set_title('Graph A: System Temperatures')
ax.set_ylabel('Temperature (°C)')
ax.set_xlabel('Time (s)')
ax.grid(True, alpha=0.3)
ax.legend(loc='upper right')

# Graph B: PCM Melt Fraction
lf_vals = np.array([get_liquid_fraction(y) for y in sol.y[2]])
ax = axs[0, 1]
ax.plot(sol.t, lf_vals, 'g-', linewidth=2)
ax.fill_between(sol.t, lf_vals, color='g', alpha=0.1)
ax.set_title('Graph B: PCM Melting Status')
ax.set_ylabel('Liquid Fraction (0=Solid, 1=Liquid)')
ax.set_xlabel('Time (s)')
ax.set_ylim(-0.05, 1.05)
ax.grid(True, alpha=0.3)

# Graph C: Fluid Heat Pickup
ax = axs[1, 0]
ax.plot(sol.t, sol.y[8], 'c-', linewidth=2)
ax.set_title('Graph C: Coolant Temperature')
ax.set_ylabel('Fluid Temp (°C)')
ax.set_xlabel('Time (s)')
ax.grid(True, alpha=0.3)

# Graph D: Cooling Power
Q_removed = M_dot * Cp_fluid * (sol.y[8] - T_inlet)
ax = axs[1, 1]
ax.plot(sol.t, Q_removed, 'k-', linewidth=1.5)
ax.set_title('Graph D: Instantaneous Heat Removal')
ax.set_ylabel('Cooling Power (Watts)')
ax.set_xlabel('Time (s)')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()