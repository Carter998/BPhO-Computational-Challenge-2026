import numpy as np
import matplotlib.pyplot as plt

# --- Physical Constants (SI units) ---
m_e = 9.1094e-31          # Electron mass (kg)
hbar = 1.0545718e-34      # Reduced Planck constant (J·s)
e_charge = 1.602e-19      # Elementary charge (C)
L_nm = 1.0                # Box width in nm
L = L_nm * 1e-9           # Convert to meters

# --- Theoretical Calculation Functions ---
def energy_eV(n, L):
    """Calculate energy in eV."""
    return (n**2 * np.pi**2 * hbar**2 / (2 * m_e * L**2)) / e_charge

def psi_sq(n, x, L):
    """Calculate probability density |psi|^2 in 1/m."""
    return (2/L) * np.sin(n * np.pi * x / L)**2

# Generate data
n_range = np.arange(1, 16) # First 15 energy states
E_vals = np.array([energy_eV(n, L) for n in n_range])

# --- Heisenberg Uncertainty Principle (HUP) Validation ---
# Theoretical Delta x
Delta_x = L * np.sqrt(1/12 - 1/(2 * n_range**2 * np.pi**2))
# Theoretical Delta p
Delta_p = n_range * np.pi * hbar / L
# Product in units of hbar
Uncertainty_prod = Delta_x * Delta_p / hbar 

# --- Plotting (Fully in English, with a global title) ---
# Use figsize to create a wide dashboard-like layout
fig = plt.figure(figsize=(15, 8))

# 1. Set the global main title to fix the "Figure 1" problem
fig.suptitle('Particle in a Box Model (L = 1.00 nm, m = Electron Mass)', fontsize=18, weight='bold')

# --- Subplot 1: Energy Levels ---
ax1 = plt.subplot(2, 2, 1)
ax1.stem(n_range, E_vals, basefmt=" ")
ax1.plot(1, E_vals[0], 'ro', markersize=10, label='Ground state (n=1)')
ax1.set_xlabel('Quantum number n')
ax1.set_ylabel('Energy E (eV)')
ax1.set_title('Energy Levels')
ax1.set_xticks(n_range[::2])
ax1.grid(True, alpha=0.3)
ax1.legend()

# --- Subplot 2: Probability Density ---
ax2 = plt.subplot(2, 1, 2) # Span the bottom area
x_vals = np.linspace(0, L, 1000)
colors = ['blue', 'orange', 'green']
for n in [1, 2, 3]:
    ax2.plot(x_vals * 1e9, psi_sq(n, x_vals, L) * 1e-9, 
             color=colors[n-1], lw=1.5, label=f'n = {n}')
ax2.set_xlabel('Position x (nm)')
ax2.set_ylabel('Probability Density (1/nm)')
ax2.set_title('Probability Density Distributions for n = 1, 2, 3')
ax2.set_xlim(0, L_nm)
ax2.grid(True, alpha=0.3)
ax2.legend()

# --- Subplot 3: Uncertainty Principle Verification ---
ax3 = plt.subplot(2, 2, 4)
ax3.plot(n_range, Uncertainty_prod, 'go-', label=r'Uncertainty Product \(\Delta x \cdot \Delta p / \hbar\)')
# Horizontal line for the theoretical minimum
ax3.axhline(y=0.5, color='r', linestyle='--', linewidth=2, label=r'Limit \(\hbar/2\)')
ax3.set_xlabel('Quantum number n')
ax3.set_ylabel(r'\(\Delta x \cdot \Delta p\) (in units of \(\hbar\))')
ax3.set_title('Uncertainty Principle Verification (HUP)')
ax3.set_xticks(n_range[::2])
ax3.grid(True, alpha=0.3)
ax3.legend()

# Adjust layout to prevent overlapping
plt.tight_layout()
# Subtitle might get cut off by tight_layout, so we adjust manually
plt.subplots_adjust(top=0.90) 

# --- Output and Save ---
# Prints a proof table to the console
print("\n----- Uncertainty Principle Proof -----")
print(f"{'n':<5} {'Δx·Δp (ℏ units)':<20} {'>= 0.5 ℏ?'}")
for n in [1, 2, 3, 5, 10, 15]:
    val = n * np.pi * np.sqrt(1/12 - 1/(2*n**2*np.pi**2))
    print(f"{n:<5} {val:<20.4f} {'Yes' if val >= 0.5 else 'NO'}")

# Save the figure as a high-resolution image for submission
plt.savefig('particle_in_box_en.png', dpi=300)
plt.show()