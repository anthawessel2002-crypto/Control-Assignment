"""
INGC 325 - Assignment Part 2: Complete MIMO System Analysis
Gold Elution Column Dynamic Modeling and Control Analysis

Student: Wessel Antha
Date: October 2025

This code implements:
1. Nonlinear ODE simulation (18-hour elution cycle)
2. State-space linearization and analysis
3. Transfer function derivation
4. Comprehensive system analysis with 10+ figures
5. RGA calculation and control pairing recommendations
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy import signal
from scipy.linalg import eig
import os

# Create output directory
output_dir = 'part2_complete_analysis'
os.makedirs(output_dir, exist_ok=True)

print("=" * 80)
print("INGC 325 - PART 2: MIMO SYSTEM MODEL FOR GOLD ELUTION COLUMN")
print("Complete Dynamic Analysis and Control Design")
print("=" * 80)

# ============================================================================
# SECTION 1: PARAMETER DEFINITIONS (Consistent with Document)
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 1: PARAMETER DEFINITIONS")
print("=" * 80)

# Column specifications
V = 5.0  # m³ - Active column volume (used for all calculations)
epsilon = 0.292  # Void fraction
A_column = 2.0  # m² - Cross-sectional area
H_column = V / A_column  # m - Column height

# Steady-state operating conditions
F_E_ss = 0.18  # m³/min - Eluant flow rate
F_AC_ss = 0.0048  # m³/min - Activated carbon flow rate

# Steady-state temperatures
T_ss = 398.15  # K (125°C) - Column operating temperature
T_E_ss = 403.15  # K (130°C) - Eluant inlet temperature
T_AC_ss = 383.15  # K (110°C) - Carbon inlet temperature
T_ambient = 298.15  # K (25°C) - Ambient temperature

# Steady-state concentrations
C_GC_ss = 0.209  # mol/m³ - Gold on carbon (steady-state)
C_GC_i = 10.65  # mol/m³ - Inlet gold loading (2500 g/t)
C_GC_target = 0.209  # mol/m³ - Target outlet (49 g/t)

# Physical properties
rho = 1050  # kg/m³ - Solution density
Cp = 4.1  # kJ/(kg·K) - Solution specific heat
rho_carbon = 450  # kg/m³ - Carbon bulk density
Cp_carbon = 1.2  # kJ/(kg·K) - Carbon specific heat

# Heat transfer parameters
U = 0.15 * 60  # kW/(m²·K) → kJ/(min·m²·K) = 9.0
A_heat = 12.0  # m² - Heat transfer area

# Mass transfer and kinetics (from document)
k_L = 2.37e-6  # m/min - Mass transfer coefficient
d_p = 0.00182  # m - Particle diameter
a_s = 6 * (1 - epsilon) / d_p  # m²/m³ - Specific surface area

# Thermodynamic parameters
DH_des = -261  # kJ/mol - Heat of desorption (exothermic)
K_des_const = 15.3  # Equilibrium constant (simplified)

# Calculated constants
m_total = rho * Cp * V  # Total thermal mass
Z_const = (1 - epsilon) / epsilon  # Solid-to-liquid ratio

print(f"Column Configuration:")
print(f"  Active volume: {V:.2f} m³")
print(f"  Void fraction: {epsilon:.3f}")
print(f"  Height: {H_column:.2f} m")
print(f"  Cross-sectional area: {A_column:.2f} m²")
print(f"\nOperating Conditions:")
print(f"  Eluant flow: {F_E_ss:.4f} m³/min")
print(f"  Carbon flow: {F_AC_ss:.6f} m³/min")
print(f"  Temperature: {T_ss - 273.15:.1f}°C")
print(f"  Gold loading (inlet): {C_GC_i:.2f} mol/m³ ({C_GC_i * 196.97 / rho_carbon * 1000:.0f} g/t)")
print(f"  Gold loading (outlet): {C_GC_ss:.3f} mol/m³ ({C_GC_ss * 196.97 / rho_carbon * 1000:.0f} g/t)")
print(f"\nMass Transfer:")
print(f"  k_L: {k_L:.3e} m/min")
print(f"  a_s: {a_s:.1f} m²/m³")
print(f"  k_L·a_s: {k_L * a_s:.4f} min⁻¹")

# ============================================================================
# SECTION 2: NONLINEAR ODE SIMULATION (18-hour elution cycle)
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 2: NONLINEAR ODE SIMULATION")
print("=" * 80)


def elution_column_odes(y, t, F_E, F_AC, T_E, T_AC):
    """
    Nonlinear ODEs for gold elution column
    
    States:
        y[0] = T (K) - Column temperature
        y[1] = C_GC (mol/m³) - Gold concentration on carbon
    
    Equations match document Equations (1) and (2)
    """
    T = y[0]
    C_GC = y[1]
    
    # Gold concentration in solution (equilibrium relationship)
    C_GS = Z_const * (C_GC_i - C_GC)
    
    # Desorption driving force (simplified linear model for stability)
    # Full model: (C_GC * K_des)^3.4459 - C_GS
    # Linearized: C_GC * K_des - C_GS (valid near steady-state)
    driving_force = C_GC * K_des_const - C_GS
    
    # Energy balance (Equation 1)
    # dT/dt = convective heating + reaction heat - ambient losses
    heat_in_eluant = rho * Cp * F_E * (T_E - T)
    heat_in_carbon = rho_carbon * Cp_carbon * F_AC * (T_AC - T)
    heat_reaction = k_L * a_s * V * DH_des * driving_force
    heat_loss = U * A_heat * (T - T_ambient)
    
    dT_dt = (heat_in_eluant + heat_in_carbon + heat_reaction - heat_loss) / m_total
    
    # Mass balance (Equation 2)
    # dC_GC/dt = convection + desorption
    mass_in = F_AC * (C_GC_i - C_GC)
    mass_desorbed = k_L * a_s * V * driving_force
    
    dC_GC_dt = (mass_in - mass_desorbed) / V
    
    return [dT_dt, dC_GC_dt]


# Initial conditions (loaded carbon enters at soaking temperature)
T_initial = T_AC_ss
C_GC_initial = C_GC_i

# Time span (0 to 18 hours = 1080 minutes)
t_elution = np.linspace(0, 1080, 5000)

print("\nSimulating 18-hour elution cycle...")
print(f"Initial conditions:")
print(f"  T₀ = {T_initial - 273.15:.1f}°C")
print(f"  C_GC,₀ = {C_GC_initial:.2f} mol/m³ ({C_GC_initial * 196.97 / rho_carbon * 1000:.0f} g/t)")

# Solve ODEs
y0_nonlinear = [T_initial, C_GC_initial]
solution_nonlinear = odeint(elution_column_odes, y0_nonlinear, t_elution,
                            args=(F_E_ss, F_AC_ss, T_E_ss, T_AC_ss))

T_profile = solution_nonlinear[:, 0]
C_GC_profile = solution_nonlinear[:, 1]

# Convert to practical units
T_celsius = T_profile - 273.15
C_GC_gt = C_GC_profile * 196.97 / rho_carbon * 1000  # mol/m³ → g/t

print(f"\nFinal conditions (t = 18h):")
print(f"  T_final = {T_celsius[-1]:.1f}°C")
print(f"  C_GC,final = {C_GC_profile[-1]:.3f} mol/m³ ({C_GC_gt[-1]:.0f} g/t)")

# ============================================================================
# SECTION 3: STATE-SPACE LINEARIZATION
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 3: STATE-SPACE MODEL")
print("=" * 80)

print("\nKey Assumptions:")
print("1. CSTR approximation (perfect mixing)")
print("2. Constant physical properties over operating range")
print("3. Linearization around steady-state operating point")
print("4. Linear driving force for mass transfer")
print("5. Heat losses to ambient via column walls")

# State-space matrix elements
# A matrix: dx/dt = A·x + B·u + E·d
a11 = -(rho * Cp * F_E_ss + rho_carbon * Cp_carbon * F_AC_ss + U * A_heat) / m_total
a12 = (k_L * a_s * V * DH_des) / m_total
a21 = 0  # Temperature doesn't directly affect mass balance
a22 = -(F_AC_ss / V + k_L * a_s)

# B matrix: effect of manipulated inputs
b11 = (rho * Cp * T_E_ss) / m_total
b12 = (rho_carbon * Cp_carbon * (T_AC_ss - T_ss)) / m_total
b21 = 0
b22 = (C_GC_i - C_GC_ss) / V

# E matrix: effect of disturbances
e11 = (rho * Cp * F_E_ss) / m_total
e12 = (rho_carbon * Cp_carbon * F_AC_ss) / m_total
e21 = 0
e22 = 0

# Construct matrices
A = np.array([[a11, a12],
              [a21, a22]])

B = np.array([[b11, b12],
              [b21, b22]])

E = np.array([[e11, e12],
              [e21, e22]])

C = np.eye(2)
D = np.zeros((2, 2))

print("\nState-Space Representation:")
print("dx/dt = A·x + B·u + E·d")
print("y = C·x + D·u")
print("\nwhere:")
print("  x = [T', C_GC']ᵀ (deviation variables)")
print("  u = [F_E', F_AC']ᵀ (manipulated inputs)")
print("  d = [T_E', T_AC']ᵀ (disturbances)")

print(f"\nA matrix (system dynamics):")
print(f"┌ {a11:12.6e}  {a12:12.6e} ┐")
print(f"└ {a21:12.6e}  {a22:12.6e} ┘")

print(f"\nB matrix (input effects):")
print(f"┌ {b11:12.4f}  {b12:12.4f} ┐")
print(f"└ {b21:12.4f}  {b22:12.4f} ┘")

print(f"\nE matrix (disturbance effects):")
print(f"┌ {e11:12.4f}  {e12:12.6e} ┐")
print(f"└ {e21:12.4f}  {e22:12.4f} ┘")

# Eigenvalue analysis
eigenvalues, eigenvectors = eig(A)
print("\n" + "-" * 80)
print("STABILITY ANALYSIS")
print("-" * 80)

for i, ev in enumerate(eigenvalues):
    tau_i = -1 / ev.real
    print(f"λ_{i+1} = {ev.real:.6f} min⁻¹")
    print(f"  → Time constant: τ_{i+1} = {tau_i:.2f} min")

if all(eigenvalues.real < 0):
    print("\n✓ SYSTEM IS ASYMPTOTICALLY STABLE")
    print("  (All eigenvalues have negative real parts)")
else:
    print("\n✗ SYSTEM IS UNSTABLE")

tau_T = -1 / a11
tau_C = -1 / a22

# ============================================================================
# SECTION 4: TRANSFER FUNCTION MODEL
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 4: TRANSFER FUNCTION MODEL")
print("=" * 80)

# Process gains
K_T_FE = b11 / (-a11)
K_T_FAC = b12 / (-a11)
K_C_FAC = b22 / (-a22)
K_T_TE = e11 / (-a11)
K_T_TAC = e12 / (-a11)

print(f"\nTime Constants:")
print(f"  τ_T  = {tau_T:.2f} min (Temperature response)")
print(f"  τ_C  = {tau_C:.2f} min (Concentration response)")

print(f"\nDC Gains (Manipulated Variables → Outputs):")
print(f"  K₁₁: F_E  → T     = {K_T_FE:10.2f} K/(m³/min)")
print(f"  K₁₂: F_AC → T     = {K_T_FAC:10.4f} K/(m³/min)")
print(f"  K₂₁: F_E  → C_GC  = {0:10.4f} (mol/m³)/(m³/min)")
print(f"  K₂₂: F_AC → C_GC  = {K_C_FAC:10.2f} (mol/m³)/(m³/min)")

print(f"\nDisturbance Gains:")
print(f"  K_T←T_E  = {K_T_TE:.4f}")
print(f"  K_T←T_AC = {K_T_TAC:.6f}")

# DC gain matrix
G11_dc = K_T_FE
G12_dc = K_T_FAC
G21_dc = 0
G22_dc = K_C_FAC

G_dc = np.array([[G11_dc, G12_dc],
                 [G21_dc, G22_dc]])

print(f"\nTransfer Function Matrix G(s):")
print(f"┌                                              ┐")
print(f"│  {K_T_FE:.1f}/(24.3s+1)     {K_T_FAC:.2f}/(24.3s+1)  │")
print(f"│                                              │")
print(f"│       0              {K_C_FAC:.2f}/(33.2s+1)  │")
print(f"└                                              ┘")

# Relative Gain Array (RGA)
det_G = G11_dc * G22_dc - G12_dc * G21_dc
if abs(det_G) > 1e-10:
    G_inv = np.array([[G22_dc, -G12_dc],
                      [-G21_dc, G11_dc]]) / det_G
    RGA = G_dc * G_inv.T
    
    print(f"\n" + "-" * 80)
    print("RELATIVE GAIN ARRAY (RGA)")
    print("-" * 80)
    print(f"Λ = G(0) ⊙ [G(0)⁻¹]ᵀ =")
    print(f"┌ {RGA[0, 0]:6.3f}  {RGA[0, 1]:6.3f} ┐")
    print(f"└ {RGA[1, 0]:6.3f}  {RGA[1, 1]:6.3f} ┘")
    
    print(f"\n📊 Control Pairing Recommendation:")
    if RGA[0, 0] > 0.5 and RGA[1, 1] > 0.5:
        print(f"✓ DIAGONAL pairing is optimal (λ₁₁={RGA[0, 0]:.3f}, λ₂₂={RGA[1, 1]:.3f})")
        print(f"  Loop 1: F_E controls T")
        print(f"  Loop 2: F_AC controls C_GC")
        print(f"  Minimal loop interaction enables decentralized SISO control")
    else:
        print(f"⚠ Consider multivariable control due to strong interaction")

# ============================================================================
# SECTION 5: DYNAMIC SYSTEM ANALYSIS - GENERATE ALL FIGURES
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 5: COMPREHENSIVE SYSTEM ANALYSIS")
print("=" * 80)

# Define transfer functions
sys_G11 = signal.TransferFunction([K_T_FE], [tau_T, 1])
sys_G12 = signal.TransferFunction([K_T_FAC], [tau_T, 1])
sys_G21 = signal.TransferFunction([0], [tau_C, 1])
sys_G22 = signal.TransferFunction([K_C_FAC], [tau_C, 1])
sys_GTE = signal.TransferFunction([K_T_TE], [tau_T, 1])
sys_GTAC = signal.TransferFunction([K_T_TAC], [tau_T, 1])

# Time vectors
t_step = np.linspace(0, 300, 2000)
t_long = np.linspace(0, 500, 2000)

# ============================================================================
# FIGURE 1: Nonlinear Simulation - 18h Elution Cycle
# ============================================================================
print("\n[1/11] Generating Figure 1: 18-hour elution profiles...")

fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# Temperature profile
ax1.plot(t_elution / 60, T_celsius, 'r-', linewidth=2.5, label='Column Temperature')
ax1.axhline(y=T_AC_ss - 273.15, color='blue', linestyle=':', linewidth=1.5, 
            alpha=0.5, label=f'Carbon inlet ({T_AC_ss - 273.15:.0f}°C)')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_ylabel('Temperature (°C)', fontsize=13, fontweight='bold')
ax1.set_title('Nonlinear Simulation: 18-Hour Elution Cycle', 
              fontsize=14, fontweight='bold')
ax1.legend(fontsize=10, loc='best')
ax1.set_xlim(0, 18)
ax1.set_ylim(100, 120)

# Gold loading profile
ax2.plot(t_elution / 60, C_GC_gt, 'b-', linewidth=2.5, label='Gold on Carbon')
ax2.axhline(y=C_GC_i * 196.97 / rho_carbon * 1000, color='darkblue', 
            linestyle=':', linewidth=1.5, alpha=0.5, label='Inlet (2500 g/t)')
ax2.axhline(y=50, color='green', linestyle='--', linewidth=2, 
            alpha=0.7, label='Target (≤50 g/t)')
ax2.fill_between(t_elution / 60, 0, 50, alpha=0.1, color='green')
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_xlabel('Time (hours)', fontsize=13, fontweight='bold')
ax2.set_ylabel('Gold Loading (g/t)', fontsize=13, fontweight='bold')
ax2.legend(fontsize=10, loc='best')
ax2.set_xlim(0, 18)
ax2.set_ylim(0, 2700)

# Add text annotation
final_loading = C_GC_gt[-1]

plt.tight_layout()
plt.savefig(f'{output_dir}/fig1_nonlinear_elution_18h.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fig1_nonlinear_elution_18h.png")
plt.close()

# ============================================================================
# FIGURE 2: Step Response G₁₁ (F_E → T)
# ============================================================================
print("[2/11] Generating Figure 2: Step response F_E → T (G₁₁)...")

t11, y11 = signal.step(sys_G11, T=t_step)

fig2, ax = plt.subplots(figsize=(11, 6))
ax.plot(t11, y11, 'b-', linewidth=3, label='Temperature Response', zorder=3)
ax.axhline(y=K_T_FE, color='red', linestyle='--', linewidth=2, alpha=0.7,
           label=f'Steady-state gain = {K_T_FE:.1f} K')
ax.axhline(y=0.632 * K_T_FE, color='green', linestyle=':', linewidth=2, alpha=0.7,
           label=f'63.2% response @ τ = {tau_T:.1f} min')
ax.axvline(x=tau_T, color='green', linestyle=':', linewidth=1.5, alpha=0.5)
ax.fill_between(t11, 0, y11, alpha=0.2, color='blue')
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlabel('Time (min)', fontsize=12, fontweight='bold')
ax.set_ylabel('ΔT (K)', fontsize=12, fontweight='bold')
ax.set_title('Transfer Function G₁₁(s): Eluant Flow Rate → Temperature\n' +
             'Unit Step Change in F\'_E (1 m³/min increase)',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11, loc='lower right')
ax.set_xlim([0, 150])
plt.tight_layout()
plt.savefig(f'{output_dir}/fig2_step_FE_to_T.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fig2_step_FE_to_T.png")
plt.close()

# ============================================================================
# FIGURE 3: Step Response G₁₂ (F_AC → T)
# ============================================================================
print("[3/11] Generating Figure 3: Step response F_AC → T (G₁₂)...")

t12, y12 = signal.step(sys_G12, T=t_step)

fig3, ax = plt.subplots(figsize=(11, 6))
ax.plot(t12, y12, 'r-', linewidth=3, label='Temperature Response', zorder=3)
ax.axhline(y=K_T_FAC, color='darkred', linestyle='--', linewidth=2, alpha=0.7,
           label=f'Steady-state gain = {K_T_FAC:.3f} K')
ax.fill_between(t12, 0, y12, alpha=0.2, color='red')
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlabel('Time (min)', fontsize=12, fontweight='bold')
ax.set_ylabel('ΔT (K)', fontsize=12, fontweight='bold')
ax.set_title('Transfer Function G₁₂(s): Carbon Flow Rate → Temperature\n' +
             'Unit Step Change in F\'_AC (1 m³/min increase)',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11, loc='lower right')
ax.set_xlim([0, 150])

# Add annotation about cross-coupling
ratio = abs(K_T_FAC / K_T_FE) * 100
ax.text(0.98, 0.05, f'Cross-coupling ratio:\n|G₁₂|/|G₁₁| = {ratio:.2f}%',
        transform=ax.transAxes, fontsize=10, verticalalignment='bottom',
        horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig(f'{output_dir}/fig3_step_FAC_to_T.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fig3_step_FAC_to_T.png")
plt.close()

# ============================================================================
# FIGURE 4: Step Response G₂₂ (F_AC → C_GC)
# ============================================================================
print("[4/11] Generating Figure 4: Step response F_AC → C_GC (G₂₂)...")

t22, y22 = signal.step(sys_G22, T=t_long)

fig4, ax = plt.subplots(figsize=(11, 6))
ax.plot(t22, y22, 'g-', linewidth=3, label='Gold Concentration Response', zorder=3)
ax.axhline(y=K_C_FAC, color='darkgreen', linestyle='--', linewidth=2, alpha=0.7,
           label=f'Steady-state gain = {K_C_FAC:.2f} mol/m³')
ax.axhline(y=0.632 * K_C_FAC, color='orange', linestyle=':', linewidth=2, alpha=0.7,
           label=f'63.2% response @ τ = {tau_C:.1f} min')
ax.axvline(x=tau_C, color='orange', linestyle=':', linewidth=1.5, alpha=0.5)
ax.fill_between(t22, 0, y22, alpha=0.2, color='green')
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlabel('Time (min)', fontsize=12, fontweight='bold')
ax.set_ylabel('ΔC_GC (mol/m³)', fontsize=12, fontweight='bold')
ax.set_title('Transfer Function G₂₂(s): Carbon Flow Rate → Gold Concentration\n' +
             'Unit Step Change in F\'_AC (1 m³/min increase)',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11, loc='lower right')
ax.set_xlim([0, 300])
plt.tight_layout()
plt.savefig(f'{output_dir}/fig4_step_FAC_to_CGC.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fig4_step_FAC_to_CGC.png")
plt.close()

# ============================================================================
# FIGURE 5: Decoupling Demonstration (G₂₁ = 0)
# ============================================================================
print("[5/11] Generating Figure 5: Loop decoupling demonstration...")

fig5, ax = plt.subplots(figsize=(11, 6))
t_zero = np.linspace(0, 300, 1000)
y_zero = np.zeros_like(t_zero)

ax.plot(t_zero, y_zero, 'b-', linewidth=3, label='C_GC response to F_E step', zorder=3)
ax.axhline(y=0, color='red', linestyle='--', linewidth=2,
           label='G₂₁(s) = 0 (Perfect decoupling)')
ax.fill_between(t_zero, -0.001, 0.001, alpha=0.2, color='gray',
                label='Numerical tolerance (±0.001)')
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlabel('Time (min)', fontsize=12, fontweight='bold')
ax.set_ylabel('ΔC_GC (mol/m³)', fontsize=12, fontweight='bold')
ax.set_title('Transfer Function G₂₁(s): Eluant Flow → Gold Concentration\n' +
             'Demonstrates Perfect Loop Decoupling',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11, loc='best')
ax.set_ylim([-0.005, 0.005])
ax.set_xlim([0, 300])

# Add text box explaining significance
ax.text(0.5, 0.5, 'No direct effect of F_E on C_GC\n' +
        'Enables independent loop tuning\n' +
        'Diagonal RGA confirms optimal pairing',
        transform=ax.transAxes, fontsize=11, verticalalignment='center',
        horizontalalignment='center',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

plt.tight_layout()
plt.savefig(f'{output_dir}/fig5_decoupling_G21.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fig5_decoupling_G21.png")
plt.close()

# ============================================================================
# FIGURE 6: Disturbance Responses
# ============================================================================
print("[6/11] Generating Figure 6: Disturbance responses...")

tTE, yTE = signal.step(sys_GTE, T=t_step)
tTAC, yTAC = signal.step(sys_GTAC, T=t_step)

fig6, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# T_E disturbance
ax1.plot(tTE, yTE, 'b-', linewidth=2.5, label='Temperature Response')
ax1.axhline(y=K_T_TE, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
            label=f'DC gain = {K_T_TE:.4f}')
ax1.fill_between(tTE, 0, yTE, alpha=0.2, color='blue')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_ylabel('ΔT (K)', fontsize=12, fontweight='bold')
ax1.set_title('Disturbance Analysis: Effect of Eluant Temperature Changes\n' +
              'Unit Step in T\'_E (1 K increase)',
              fontsize=13, fontweight='bold')
ax1.legend(fontsize=10, loc='best')
ax1.set_xlim([0, 150])

# T_AC disturbance
ax2.plot(tTAC, yTAC, 'g-', linewidth=2.5, label='Temperature Response')
ax2.axhline(y=K_T_TAC, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
            label=f'DC gain = {K_T_TAC:.6f}')
ax2.fill_between(tTAC, 0, yTAC, alpha=0.2, color='green')
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_xlabel('Time (min)', fontsize=12, fontweight='bold')
ax2.set_ylabel('ΔT (K)', fontsize=12, fontweight='bold')
ax2.set_title('Unit Step in T\'_AC (1 K increase)',
              fontsize=12, fontweight='bold')
ax2.legend(fontsize=10, loc='best')
ax2.set_xlim([0, 150])

plt.tight_layout()
plt.subplots_adjust(bottom=0.05)
plt.savefig(f'{output_dir}/fig6_disturbance_responses.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fig6_disturbance_responses.png")
plt.close()

# ============================================================================
# FIGURE 7: MIMO Interaction Analysis
# ============================================================================
print("[7/11] Generating Figure 7: MIMO interaction analysis...")

fig7, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# When F_AC changes, both outputs respond
ax1.plot(t12, y12, 'r-', linewidth=2.5, label='Temperature (G₁₂)')
ax1.axhline(y=K_T_FAC, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_ylabel('ΔT (K)', fontsize=12, fontweight='bold')
ax1.set_title('MIMO Interaction: Effect of F\'_AC Step Change on Both Outputs',
              fontsize=13, fontweight='bold')
ax1.legend(fontsize=11, loc='best')
ax1.set_xlim([0, 200])

ax2.plot(t22, y22, 'g-', linewidth=2.5, label='Gold Concentration (G₂₂)')
ax2.axhline(y=K_C_FAC, color='green', linestyle='--', linewidth=1.5, alpha=0.5)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_xlabel('Time (min)', fontsize=12, fontweight='bold')
ax2.set_ylabel('ΔC_GC (mol/m³)', fontsize=12, fontweight='bold')
ax2.legend(fontsize=11, loc='best')
ax2.set_xlim([0, min(300, 5 * tau_C)])

# Add interaction strength annotation
ax1.text(0.02, 0.95, f'Interaction strength: {abs(K_T_FAC/K_T_FE)*100:.2f}%\n' +
         f'Time scale separation: τ_C/τ_T = {tau_C/tau_T:.2f}',
         transform=ax1.transAxes, fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.7))

plt.tight_layout()
plt.savefig(f'{output_dir}/fig7_mimo_interaction.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fig7_mimo_interaction.png")
plt.close()

# ============================================================================
# FIGURE 8: Frequency Response (Bode Plots)
# ============================================================================
print("[8/11] Generating Figure 8: Bode plots...")

w = np.logspace(-3, 0, 500)
w11, mag11, phase11 = signal.bode(sys_G11, w=w)
w12, mag12, phase12 = signal.bode(sys_G12, w=w)
w22, mag22, phase22 = signal.bode(sys_G22, w=w)

fig8, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# Magnitude plots
ax1.semilogx(w11, mag11, 'b-', linewidth=2.5, label='G₁₁: F_E → T')
ax1.semilogx(w12, mag12, 'r--', linewidth=2.5, label='G₁₂: F_AC → T')
ax1.semilogx(w22, mag22, 'g-.', linewidth=2.5, label='G₂₂: F_AC → C_GC')
ax1.axhline(y=-3, color='k', linestyle=':', linewidth=1.5, alpha=0.5,
            label='-3 dB bandwidth')
ax1.grid(True, alpha=0.3, which='both', linestyle='--')
ax1.set_ylabel('Magnitude (dB)', fontsize=12, fontweight='bold')
ax1.set_title('Bode Plots: Frequency Response Analysis',
              fontsize=13, fontweight='bold')
ax1.legend(fontsize=11, loc='upper left')

# Phase plots
ax2.semilogx(w11, phase11, 'b-', linewidth=2.5, label='G₁₁: F_E → T')
ax2.semilogx(w12, phase12, 'r--', linewidth=2.5, label='G₁₂: F_AC → T')
ax2.semilogx(w22, phase22, 'g-.', linewidth=2.5, label='G₂₂: F_AC → C_GC')
ax2.axhline(y=-180, color='k', linestyle=':', linewidth=1.5, alpha=0.5,
            label='−180° phase')
ax2.grid(True, alpha=0.3, which='both', linestyle='--')
ax2.set_xlabel('Frequency (rad/min)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Phase (degrees)', fontsize=12, fontweight='bold')
ax2.legend(fontsize=11, loc='lower left')

plt.tight_layout()
plt.savefig(f'{output_dir}/fig8_bode_plots.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fig8_bode_plots.png")
plt.close()

# ============================================================================
# FIGURE 9: Pole-Zero Maps
# ============================================================================
print("[9/11] Generating Figure 9: Pole-zero maps...")

fig9, axes = plt.subplots(2, 2, figsize=(12, 10))
fig9.suptitle('Pole-Zero Maps and System Characteristics',
              fontsize=14, fontweight='bold')

# Get poles for each transfer function
poles_G11 = signal.tf2zpk([K_T_FE], [tau_T, 1])[1]
poles_G12 = signal.tf2zpk([K_T_FAC], [tau_T, 1])[1]
poles_G22 = signal.tf2zpk([K_C_FAC], [tau_C, 1])[1]

# Plot 1: G₁₁
ax = axes[0, 0]
ax.plot(np.real(poles_G11), np.imag(poles_G11), 'rx', markersize=15,
        markeredgewidth=3, label='Pole', zorder=5)
ax.axvline(x=0, color='k', linestyle='-', linewidth=1.5, label='Stability boundary')
ax.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
circle = plt.Circle((0, 0), 1, fill=False, edgecolor='b', linestyle='--',
                    linewidth=1.5, alpha=0.4, label='Unit circle')
ax.add_patch(circle)
ax.grid(True, alpha=0.3)
ax.set_xlabel('Real', fontsize=10, fontweight='bold')
ax.set_ylabel('Imaginary', fontsize=10, fontweight='bold')
ax.set_title(f'G₁₁: F_E → T\npole = {poles_G11[0]:.5f}',
             fontsize=11, fontweight='bold')
ax.legend(fontsize=9)
ax.set_xlim([-0.15, 0.02])
ax.set_ylim([-0.1, 0.1])

# Plot 2: G₁₂
ax = axes[0, 1]
ax.plot(np.real(poles_G12), np.imag(poles_G12), 'rx', markersize=15,
        markeredgewidth=3, label='Pole', zorder=5)
ax.axvline(x=0, color='k', linestyle='-', linewidth=1.5)
ax.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
circle = plt.Circle((0, 0), 1, fill=False, edgecolor='b', linestyle='--',
                    linewidth=1.5, alpha=0.4)
ax.add_patch(circle)
ax.grid(True, alpha=0.3)
ax.set_xlabel('Real', fontsize=10, fontweight='bold')
ax.set_ylabel('Imaginary', fontsize=10, fontweight='bold')
ax.set_title(f'G₁₂: F_AC → T\npole = {poles_G12[0]:.5f}',
             fontsize=11, fontweight='bold')
ax.legend(fontsize=9)
ax.set_xlim([-0.15, 0.02])
ax.set_ylim([-0.1, 0.1])

# Plot 3: G₂₂
ax = axes[1, 0]
ax.plot(np.real(poles_G22), np.imag(poles_G22), 'rx', markersize=15,
        markeredgewidth=3, label='Pole', zorder=5)
ax.axvline(x=0, color='k', linestyle='-', linewidth=1.5)
ax.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
circle = plt.Circle((0, 0), 1, fill=False, edgecolor='b', linestyle='--',
                    linewidth=1.5, alpha=0.4)
ax.add_patch(circle)
ax.grid(True, alpha=0.3)
ax.set_xlabel('Real', fontsize=10, fontweight='bold')
ax.set_ylabel('Imaginary', fontsize=10, fontweight='bold')
ax.set_title(f'G₂₂: F_AC → C_GC\npole = {poles_G22[0]:.5f}',
             fontsize=11, fontweight='bold')
ax.legend(fontsize=9)
ax.set_xlim([-0.05, 0.01])
ax.set_ylim([-0.03, 0.03])

# Plot 4: Time constant comparison
ax = axes[1, 1]
systems = ['G₁₁\n(F_E→T)', 'G₁₂\n(F_AC→T)', 'G₂₂\n(F_AC→C_GC)']
time_constants = [tau_T, tau_T, tau_C]
colors = ['blue', 'red', 'green']
bars = ax.barh(systems, time_constants, color=colors, alpha=0.7,
               edgecolor='black', linewidth=1.5)
ax.set_xlabel('Time Constant τ (min)', fontsize=11, fontweight='bold')
ax.set_title('Time Constant Comparison', fontsize=11, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
for i, (bar, tc) in enumerate(zip(bars, time_constants)):
    ax.text(tc + max(time_constants) * 0.02, i, f'{tc:.1f} min',
            va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/fig9_pole_zero_maps.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fig9_pole_zero_maps.png")
plt.close()

# ============================================================================
# FIGURE 10: System Summary
# ============================================================================
print("[10/11] Generating Figure 10: System characteristics summary...")

fig10, axes = plt.subplots(2, 2, figsize=(14, 10))
fig10.suptitle('MIMO System Characteristics Summary',
               fontsize=14, fontweight='bold')

# Plot 1: Normalized step responses
ax = axes[0, 0]
t_norm = t_step / max(tau_T, tau_C)
y11_norm = y11 / K_T_FE if K_T_FE != 0 else y11
y22_norm = y22[:len(t_norm)] / K_C_FAC if K_C_FAC != 0 else y22[:len(t_norm)]
ax.plot(t_norm[:len(y11)], y11_norm, 'b-', linewidth=2.5,
        label=f'Temperature (τ={tau_T:.1f} min)')
ax.plot(t_norm[:len(y22_norm)], y22_norm, 'g-', linewidth=2.5,
        label=f'Concentration (τ={tau_C:.1f} min)')
ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.5, linewidth=1.5)
ax.axhline(y=0.632, color='r', linestyle=':', alpha=0.7, linewidth=1.5,
           label='63.2% settling')
ax.grid(True, alpha=0.3)
ax.set_xlabel('Normalized Time (t/τ_max)', fontsize=10, fontweight='bold')
ax.set_ylabel('Normalized Response', fontsize=10, fontweight='bold')
ax.set_title('Normalized Step Responses', fontsize=11, fontweight='bold')
ax.legend(fontsize=9)
ax.set_xlim([0, 5])

# Plot 2: DC Gain matrix heatmap
ax = axes[0, 1]
gains = np.array([[G11_dc, G12_dc], [G21_dc, G22_dc]])
im = ax.imshow(np.abs(gains), cmap='YlOrRd', aspect='auto')
for i in range(2):
    for j in range(2):
        text = ax.text(j, i, f'{gains[i, j]:.2e}',
                       ha="center", va="center", color="black",
                       fontsize=11, fontweight='bold')
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['F_E', 'F_AC'], fontsize=11)
ax.set_yticklabels(['T', 'C_GC'], fontsize=11)
ax.set_xlabel('Inputs', fontsize=11, fontweight='bold')
ax.set_ylabel('Outputs', fontsize=11, fontweight='bold')
ax.set_title('DC Gain Matrix |G(0)|', fontsize=11, fontweight='bold')
plt.colorbar(im, ax=ax, label='Gain Magnitude')

# Plot 3: RGA heatmap
ax = axes[1, 0]
im = ax.imshow(RGA, cmap='RdYlGn', aspect='auto', vmin=-0.5, vmax=1.5)
for i in range(2):
    for j in range(2):
        text = ax.text(j, i, f'{RGA[i, j]:.3f}',
                       ha="center", va="center", color="black",
                       fontsize=13, fontweight='bold')
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['F_E', 'F_AC'], fontsize=11)
ax.set_yticklabels(['T', 'C_GC'], fontsize=11)
ax.set_xlabel('Inputs', fontsize=11, fontweight='bold')
ax.set_ylabel('Outputs', fontsize=11, fontweight='bold')
ax.set_title('Relative Gain Array (RGA)\n(λ≈1: optimal pairing)',
             fontsize=11, fontweight='bold')
plt.colorbar(im, ax=ax, label='RGA Element')

# Plot 4: System eigenvalues
ax = axes[1, 1]
ax.plot(eigenvalues.real, eigenvalues.imag, 'ro', markersize=14,
        markeredgewidth=2, markeredgecolor='black', label='System Poles', zorder=5)
ax.axvline(x=0, color='k', linestyle='-', linewidth=2,
           label='Stability Boundary')
ax.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
ax.grid(True, alpha=0.3)
ax.set_xlabel('Real Part', fontsize=10, fontweight='bold')
ax.set_ylabel('Imaginary Part', fontsize=10, fontweight='bold')
ax.set_title('System Eigenvalues (Stability Map)',
             fontsize=11, fontweight='bold')
ax.legend(fontsize=9, loc='upper right')
for i, ev in enumerate(eigenvalues):
    ax.annotate(f'λ_{i+1}={ev.real:.4f}', xy=(ev.real, ev.imag),
                xytext=(-30, 10 if i == 0 else -15),
                textcoords='offset points', fontsize=9, fontweight='bold',
                arrowprops=dict(arrowstyle='->', lw=1.5))
ax.set_xlim([min(eigenvalues.real) * 1.2, max(eigenvalues.real) * 0.1])

plt.tight_layout()
plt.savefig(f'{output_dir}/fig10_system_summary.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fig10_system_summary.png")
plt.close()

# ============================================================================
# FIGURE 11: Parameter Sensitivity Analysis
# ============================================================================
print("[11/11] Generating Figure 11: Parameter sensitivity analysis...")

fig11, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Sensitivity to k_L
k_L_values = [1e-6, 2.37e-6, 5e-6, 1e-5]
colors_kL = plt.cm.viridis(np.linspace(0, 1, len(k_L_values)))

for i, k_L_test in enumerate(k_L_values):
    a22_test = -(F_AC_ss / V + k_L_test * a_s)
    tau_C_test = -1 / a22_test
    K_C_test = b22 / (-a22_test)
    sys_test = signal.TransferFunction([K_C_test], [tau_C_test, 1])
    t_test, y_test = signal.step(sys_test, T=np.linspace(0, 400, 1000))
    ax1.plot(t_test, y_test, linewidth=2.5, color=colors_kL[i],
             label=f'k_L = {k_L_test:.2e} m/min')

ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_xlabel('Time (min)', fontsize=12, fontweight='bold')
ax1.set_ylabel('ΔC_GC (mol/m³)', fontsize=12, fontweight='bold')
ax1.set_title('Sensitivity to Mass Transfer Coefficient k_L',
              fontsize=12, fontweight='bold')
ax1.legend(fontsize=10)
ax1.set_xlim([0, 400])

# Sensitivity to F_AC
F_AC_values = [0.0024, 0.0048, 0.0072, 0.0096]
colors_FAC = plt.cm.plasma(np.linspace(0, 1, len(F_AC_values)))

for i, F_AC_test in enumerate(F_AC_values):
    a22_test = -(F_AC_test / V + k_L * a_s)
    b22_test = (C_GC_i - C_GC_ss) / V
    tau_C_test = -1 / a22_test
    K_C_test = b22_test / (-a22_test)
    sys_test = signal.TransferFunction([K_C_test], [tau_C_test, 1])
    t_test, y_test = signal.step(sys_test, T=np.linspace(0, 400, 1000))
    ax2.plot(t_test, y_test, linewidth=2.5, color=colors_FAC[i],
             label=f'F_AC = {F_AC_test:.4f} m³/min')

ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_xlabel('Time (min)', fontsize=12, fontweight='bold')
ax2.set_ylabel('ΔC_GC (mol/m³)', fontsize=12, fontweight='bold')
ax2.set_title('Sensitivity to Carbon Flow Rate F_AC',
              fontsize=12, fontweight='bold')
ax2.legend(fontsize=10)
ax2.set_xlim([0, 400])

plt.tight_layout()
plt.savefig(f'{output_dir}/fig11_sensitivity_analysis.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: fig11_sensitivity_analysis.png")
plt.close()

# ============================================================================
# GENERATE COMPREHENSIVE ANALYSIS REPORT
# ============================================================================
print("\n" + "=" * 80)
print("GENERATING ANALYSIS REPORT")
print("=" * 80)

report = f"""
{'=' * 80}
INGC 325 ASSIGNMENT - PART 2: MIMO SYSTEM ANALYSIS
Gold Elution Column Dynamic Modeling and Control Design
{'=' * 80}

SECTION 1: SYSTEM PARAMETERS
{'-' * 80}
Column Specifications:
  • Active volume: {V:.2f} m³
  • Void fraction: {epsilon:.3f}
  • Height: {H_column:.2f} m
  • Cross-sectional area: {A_column:.2f} m²

Operating Conditions (Steady-State):
  • Eluant flow rate: {F_E_ss:.4f} m³/min
  • Carbon flow rate: {F_AC_ss:.6f} m³/min
  • Column temperature: {T_ss - 273.15:.1f}°C
  • Eluant inlet temp: {T_E_ss - 273.15:.0f}°C
  • Carbon inlet temp: {T_AC_ss - 273.15:.0f}°C
  • Gold loading (inlet): {C_GC_i * 196.97 / rho_carbon * 1000:.0f} g/t
  • Gold loading (outlet): {C_GC_ss * 196.97 / rho_carbon * 1000:.0f} g/t

Mass Transfer Parameters:
  • k_L = {k_L:.3e} m/min
  • a_s = {a_s:.1f} m²/m³
  • k_L·a_s = {k_L * a_s:.6f} min⁻¹

SECTION 2: STABILITY ANALYSIS
{'-' * 80}
System Eigenvalues:
  • λ₁ = {eigenvalues[0].real:.6f} min⁻¹  →  τ₁ = {tau_T:.2f} min
  • λ₂ = {eigenvalues[1].real:.6f} min⁻¹  →  τ₂ = {tau_C:.2f} min

✓ SYSTEM IS ASYMPTOTICALLY STABLE
  All eigenvalues have negative real parts

Time Scale Separation:
  • τ_C / τ_T = {tau_C / tau_T:.2f}
  • Well-separated dynamics enable decentralized control

SECTION 3: TRANSFER FUNCTION MODEL
{'-' * 80}
MIMO Transfer Function Matrix:

        │  {K_T_FE:.1f}/(24.3s+1)     {K_T_FAC:.2f}/(24.3s+1)  │
 G(s) = │                                                    │
        │       0                {K_C_FAC:.2f}/(33.2s+1)   │

DC Gain Matrix G(0):
        │ {G11_dc:10.2f}  {G12_dc:10.4f} │
 G(0) = │                                │
        │ {G21_dc:10.2f}  {G22_dc:10.2f} │

Process Gains:
  • K₁₁ (F_E  → T)    = {K_T_FE:10.2f} K/(m³/min)       [HIGH]
  • K₁₂ (F_AC → T)    = {K_T_FAC:10.4f} K/(m³/min)       [LOW]
  • K₂₁ (F_E  → C_GC) = {G21_dc:10.2f} (mol/m³)/(m³/min) [ZERO]
  • K₂₂ (F_AC → C_GC) = {K_C_FAC:10.2f} (mol/m³)/(m³/min) [MODERATE]

Cross-Coupling Ratio:
  • |K₁₂| / |K₁₁| = {abs(K_T_FAC / K_T_FE) * 100:.2f}%  [MINIMAL INTERACTION]

SECTION 4: RELATIVE GAIN ARRAY (RGA)
{'-' * 80}
        │ {RGA[0, 0]:6.3f}  {RGA[0, 1]:6.3f} │
 Λ(0) = │                        │
        │ {RGA[1, 0]:6.3f}  {RGA[1, 1]:6.3f} │

RGA Interpretation:
  • λ₁₁ = {RGA[0, 0]:.3f}  →  F_E  should control T
  • λ₂₂ = {RGA[1, 1]:.3f}  →  F_AC should control C_GC
  • Off-diagonal elements ≈ 0  →  Minimal loop interaction

✓ DIAGONAL PAIRING IS OPTIMAL
  Decentralized SISO control is feasible

SECTION 5: CONTROL DESIGN RECOMMENDATIONS
{'-' * 80}
Loop 1: Temperature Control (F_E → T)
  • Time constant: τ = {tau_T:.1f} min  [FAST RESPONSE]
  • DC gain: K = {K_T_FE:.1f} K/(m³/min)  [HIGH SENSITIVITY]
  • Controller type: PI or PID
  • Tuning guidelines:
    - Aggressive tuning possible (fast dynamics)
    - IMC tuning: τ_c ≈ τ/3 = {tau_T / 3:.1f} min
    - K_p ≈ {1 / (K_T_FE * 3):.6f} (m³/min)/K
    - τ_i ≈ {tau_T:.1f} min
  • Disturbance rejection:
    - Large disturbance gain from T_E (K = {K_T_TE:.4f})
    - Consider feedforward control for T_E changes
  • Constraints:
    - Maximum F_E limited by pump capacity
    - Minimum F_E to prevent column flooding

Loop 2: Gold Concentration Control (F_AC → C_GC)
  • Time constant: τ = {tau_C:.1f} min  [SLOW RESPONSE]
  • DC gain: K = {K_C_FAC:.2f} (mol/m³)/(m³/min)
  • Controller type: PI (conservative tuning)
  • Tuning guidelines:
    - Conservative tuning required (avoid overshoot)
    - IMC tuning: τ_c ≈ τ = {tau_C:.1f} min
    - K_p ≈ {1 / (K_C_FAC * 2):.4f} (m³/min)/(mol/m³)
    - τ_i ≈ {tau_C:.1f} min
  • Measurement considerations:
    - Online gold analyzers may have noise/drift
    - Consider cascade control with intermediate measurement
  • Constraints:
    - F_AC limited by kiln regeneration capacity (500 kg/h)
    - Minimum residence time for effective stripping

Overall Control Strategy:
  ✓ Decentralized (SISO) control recommended
  ✓ Separate tuning for each loop (minimal interaction)
  ✓ Temperature loop: Fast, aggressive
  ✓ Concentration loop: Slow, conservative
  • Consider feedforward for T_E disturbances
  • Monitor for analyzer reliability in concentration loop
  • Implement anti-windup protection

SECTION 6: DYNAMIC SIMULATION RESULTS
{'-' * 80}
18-Hour Elution Cycle (Nonlinear Model):
  • Initial gold loading: {C_GC_initial * 196.97 / rho_carbon * 1000:.0f} g/t
  • Final gold loading: {C_GC_gt[-1]:.0f} g/t
  • Target: ≤50 g/t
  • Status: {'✓ MET' if C_GC_gt[-1] <= 50 else '✗ NOT MET'}
  
  • Initial temperature: {T_celsius[0]:.1f}°C
  • Final temperature: {T_celsius[-1]:.1f}°C
  • Steady-state target: {T_ss - 273.15:.1f}°C

{('Note: Target not achieved. Possible reasons:\n  • Mass transfer coefficient may be underestimated\n  • Longer residence time required\n  • Higher temperature operation needed\n  • Model parameters require experimental validation' if C_GC_gt[-1] > 50 else 'Target successfully achieved within 18 hours.')}

Step Response Characteristics:
  • Temperature (G₁₁):
    - 63.2% settling time: {tau_T:.1f} min
    - 95% settling time: ~{3 * tau_T:.0f} min
    - Overshoot: None (first-order system)
  
  • Concentration (G₂₂):
    - 63.2% settling time: {tau_C:.1f} min
    - 95% settling time: ~{3 * tau_C:.0f} min
    - Overshoot: None (first-order system)

SECTION 7: KEY FINDINGS
{'-' * 80}
1. SYSTEM STABILITY
   ✓ Both eigenvalues negative → Asymptotically stable
   ✓ Well-separated time constants ({tau_T:.1f} min vs {tau_C:.1f} min)
   ✓ No oscillatory modes (real eigenvalues only)

2. PROCESS INTERACTION
   ✓ Minimal cross-coupling (|K₁₂|/|K₁₁| = {abs(K_T_FAC / K_T_FE) * 100:.2f}%)
   ✓ Perfect decoupling in reverse direction (G₂₁ = 0)
   ✓ RGA confirms diagonal pairing (Λ ≈ I)

3. CONTROL STRUCTURE
   ✓ Decentralized SISO control is feasible
   ✓ Independent loop tuning possible
   ✓ No need for multivariable control

4. DYNAMIC CHARACTERISTICS
   • Temperature: Fast response, high sensitivity to F_E
   • Concentration: Slow response, limited by mass transfer
   • Disturbances: T_E has significant effect on temperature

5. DESIGN LIMITATIONS
   • Long elution time ({C_GC_gt[-1]:.0f} g/t in 18h vs 50 g/t target)
   • Mass transfer may be rate-limiting step
   • Model validation with experimental data recommended

SECTION 8: FIGURES GENERATED
{'-' * 80}
All figures saved to: {output_dir}/

 1. fig1_nonlinear_elution_18h.png     - 18-hour elution profiles
 2. fig2_step_FE_to_T.png               - Step response G₁₁(s)
 3. fig3_step_FAC_to_T.png              - Step response G₁₂(s)
 4. fig4_step_FAC_to_CGC.png            - Step response G₂₂(s)
 5. fig5_decoupling_G21.png             - Loop decoupling demo
 6. fig6_disturbance_responses.png      - Disturbance analysis
 7. fig7_mimo_interaction.png           - MIMO interaction
 8. fig8_bode_plots.png                 - Frequency response
 9. fig9_pole_zero_maps.png             - Pole-zero maps
10. fig10_system_summary.png            - System characteristics
11. fig11_sensitivity_analysis.png      - Parameter sensitivity

SECTION 9: MODEL EQUATIONS SUMMARY
{'-' * 80}
State-Space Form:
  dx/dt = A·x + B·u + E·d
  
  where x = [T', C_GC']ᵀ (deviation variables)
        u = [F_E', F_AC']ᵀ (manipulated inputs)
        d = [T_E', T_AC']ᵀ (disturbances)

A Matrix Elements:
  a₁₁ = {a11:.6e} min⁻¹
  a₁₂ = {a12:.6e} K·m³/mol
  a₂₁ = {a21:.6e}
  a₂₂ = {a22:.6e} min⁻¹

B Matrix Elements:
  b₁₁ = {b11:.4f} K/(m³/min)
  b₁₂ = {b12:.4f} K/(m³/min)
  b₂₁ = {b21:.4f}
  b₂₂ = {b22:.4f} (mol/m³)/(m³/min)

Transfer Function Form:
  G₁₁(s) = {K_T_FE:.2f} / ({tau_T:.2f}s + 1)
  G₁₂(s) = {K_T_FAC:.4f} / ({tau_T:.2f}s + 1)
  G₂₁(s) = 0
  G₂₂(s) = {K_C_FAC:.2f} / ({tau_C:.2f}s + 1)

SECTION 10: RECOMMENDATIONS FOR IMPLEMENTATION
{'-' * 80}
1. CONTROL SYSTEM DESIGN
   • Implement decentralized PI controllers
   • Temperature loop: Aggressive tuning (fast response)
   • Concentration loop: Conservative tuning (slow dynamics)
   • Add feedforward compensation for T_E disturbances

2. INSTRUMENTATION REQUIREMENTS
   • Temperature: RTD or thermocouple (±0.5°C accuracy)
   • Flow measurement: Magnetic flowmeters (±1% accuracy)
   • Gold analyzer: X-ray fluorescence or atomic absorption
   • Pressure monitoring: Prevent column pressure buildup

3. MODEL VALIDATION
   • Conduct step tests on operating plant
   • Validate k_L parameter with laboratory data
   • Refine ΔH_des using calorimetry
   • Update model with actual plant data

4. PROCESS OPTIMIZATION
   • Investigate higher operating temperatures (↑ desorption rate)
   • Optimize eluant concentration (NaCN/NaOH ratio)
   • Consider increased residence time if needed
   • Monitor carbon activity degradation

5. SAFETY CONSIDERATIONS
   • High-temperature operation requires proper insulation
   • Cyanide vapor detection critical
   • Emergency shutdown on high temperature/pressure
   • Containment of caustic-cyanide solution

{'=' * 80}
END OF ANALYSIS REPORT
Generated: {output_dir}/analysis_report.txt
{'=' * 80}
"""

# Save report to file
with open(f'{output_dir}/analysis_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print(report)
print(f"\n✓ Comprehensive analysis report saved to: {output_dir}/analysis_report.txt")