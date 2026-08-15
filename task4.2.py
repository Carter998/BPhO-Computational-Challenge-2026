import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider, RadioButtons
from matplotlib.patches import Rectangle, Circle

# ---------- Physical Constants ----------
H = 6.626e-34      # Planck constant (J·s)
C = 3.0e8          # Speed of light (m/s)
E_CHARGE = 1.602e-19  # Elementary charge (C)
ELECTRON_MASS = 9.11e-31  # Electron mass (kg)

# ---------- Metal Work Functions (eV) ----------
METALS = {
    "Sodium (Na)": 2.28,
    "Aluminum (Al)": 4.08,
    "Copper (Cu)": 4.70,
    "Silver (Ag)": 4.73,
    "Platinum (Pt)": 6.35,
}

# ---------- Helper: Wavelength to RGB ----------
def wavelength_to_rgb(wl_nm):
    """Convert wavelength (nm) to an approximate RGB color tuple."""
    if wl_nm < 380 or wl_nm > 780:
        return (0.5, 0.5, 0.5)  # Invisible (IR/UV) shown as gray
    if wl_nm < 440:
        return (0.5, 0.0, 1.0)
    elif wl_nm < 490:
        return (0.0, 0.5, 1.0)
    elif wl_nm < 510:
        return (0.0, 1.0, 0.5)
    elif wl_nm < 580:
        return (0.5, 1.0, 0.0)
    elif wl_nm < 645:
        return (1.0, 0.5, 0.0)
    else:
        return (1.0, 0.0, 0.0)

# ---------- Create Figure and Subplots ----------
fig = plt.figure(num="Photoelectric Effect Simulator", figsize=(14, 7))
fig.suptitle("Photoelectric Effect Simulator", fontsize=16)

# --- Left: Vacuum Tube Animation ---
ax_left = plt.subplot(1, 2, 1)
ax_left.set_xlim(-0.5, 5.5)
ax_left.set_ylim(-1.5, 2.5)
ax_left.set_aspect('equal')
ax_left.axis('off')
ax_left.set_title("Vacuum Tube (Live)")

# Draw electrodes
cathode = Rectangle((-0.3, -1.2), 0.4, 2.4, facecolor='#D2691E', edgecolor='black', label='Cathode')
anode = Rectangle((4.9, -1.2), 0.4, 2.4, facecolor='#4682B4', edgecolor='black', label='Anode')
ax_left.add_patch(cathode)
ax_left.add_patch(anode)
ax_left.text(-0.1, 1.3, "Cathode", ha='center', fontsize=8)
ax_left.text(5.1, 1.3, "Anode", ha='center', fontsize=8)

# Light beam (translucent rectangle)
light_beam = Rectangle((0.0, -0.6), 3.5, 1.2, alpha=0.3)
ax_left.add_patch(light_beam)

# Dynamic storage for particles
photons = []      # List of dicts: {'x', 'y', 'color', 'speed'}
electrons = []    # List of dicts: {'x', 'y', 'ke', 'active'}

# Current display text
current_text = ax_left.text(2.5, -2.0, "Current: 0.00 µA", ha='center', fontsize=12, weight='bold')

# --- Right: Stopping Voltage vs Frequency ---
ax_right = plt.subplot(1, 2, 2)
ax_right.set_xlabel("Frequency (10^15 Hz)")
ax_right.set_ylabel("Stopping voltage (V)")
ax_right.set_title("Stopping Voltage vs Frequency")
ax_right.grid(True, linestyle='--', alpha=0.6)
ax_right.set_xlim(0.5, 2.0)
ax_right.set_ylim(-1, 6)

# Theoretical curve and markers
f_plot = np.linspace(0.5, 2.0, 200) * 1e15
line, = ax_right.plot([], [], lw=2, label='Theory')
point, = ax_right.plot([], [], 'ro', markersize=8, label='Current state')  # Operating point
threshold_line = ax_right.axvline(x=0, color='gray', linestyle='--', alpha=0.5, label='Threshold')
ax_right.axhline(y=0, color='k', linewidth=0.5)
ax_right.legend(loc='upper left')

# ---------- Interactive Widgets ----------
plt.subplots_adjust(bottom=0.25, left=0.1, right=0.95)

# Metal selection (Radio buttons)
rax = plt.axes([0.15, 0.05, 0.15, 0.12])
radio = RadioButtons(rax, list(METALS.keys()), active=0)

# Wavelength slider (nm)
ax_wl = plt.axes([0.4, 0.1, 0.2, 0.03])
slider_wl = Slider(ax_wl, 'Wavelength (nm)', 200, 800, valinit=500, valstep=1)

# Voltage slider (V)
ax_v = plt.axes([0.4, 0.05, 0.2, 0.03])
slider_v = Slider(ax_v, 'Voltage (V)', -3, 3, valinit=0, valstep=0.1)

# Intensity slider (%)
ax_i = plt.axes([0.7, 0.1, 0.2, 0.03])
slider_i = Slider(ax_i, 'Intensity (%)', 10, 100, valinit=50, valstep=1)

# ---------- Animation Update Function ----------
def update(frame):
    # 1. Read current slider values
    wl_nm = slider_wl.val
    voltage = slider_v.val
    intensity = slider_i.val / 100.0
    metal_name = radio.value_selected
    phi_eV = METALS[metal_name]

    # 2. Calculate photon energy and electron kinetic energy
    E_photon = H * C / (wl_nm * 1e-9)          # Joules
    E_photon_eV = E_photon / E_CHARGE
    KE_eV = E_photon_eV - phi_eV               # Initial kinetic energy (eV)
    KE = KE_eV * E_CHARGE                      # Joules

    # 3. Update light beam appearance
    beam_color = wavelength_to_rgb(wl_nm)
    light_beam.set_facecolor(beam_color)
    light_beam.set_alpha(intensity * 0.6)

    # ----- Photon Emission (Particle Flow) -----
    if intensity > 0 and len(photons) < 30 and np.random.rand() < intensity * 0.3:
        # Emit a photon from the lamp region
        x0 = 3.8 + np.random.rand() * 0.5
        y0 = 0.0 + np.random.rand() * 0.8 - 0.4
        photons.append({
            'x': x0,
            'y': y0,
            'color': beam_color,
            'speed': 0.08 + 0.02 * np.random.rand()
        })

    # Update photon positions (move leftwards)
    for p in photons[:]:
        p['x'] -= p['speed']
        if p['x'] < -0.5:   # Off-screen left
            photons.remove(p)
        elif p['x'] < 0.1 and KE > 0:  # Reaches cathode
            # Check if stopping voltage prevents emission
            if voltage < 0:
                # Retarding voltage: only emit if KE_eV + voltage > 0
                if KE_eV + voltage > 0:
                    ke_after = (KE_eV + voltage) * E_CHARGE
                    if ke_after > 0:
                        electrons.append({
                            'x': 0.2,
                            'y': p['y'],
                            'ke': ke_after,
                            'active': True
                        })
            else:
                # Accelerating voltage: add energy
                ke_after = KE + voltage * E_CHARGE
                if ke_after > 0:
                    electrons.append({
                        'x': 0.2,
                        'y': p['y'],
                        'ke': ke_after,
                        'active': True
                    })
            # Photon is absorbed
            photons.remove(p)

    # ----- Electron Movement -----
    current = 0.0  # µA
    for elec in electrons[:]:
        if not elec['active']:
            continue
        # Speed is proportional to sqrt(2*KE/m)
        v = np.sqrt(2 * elec['ke'] / ELECTRON_MASS) * 1e-6  # Scaled for smooth animation
        elec['x'] += 0.5 + v * 0.001
        if elec['x'] >= 4.8:  # Reaches anode
            current += 0.1 * (elec['ke'] / E_CHARGE)
            elec['active'] = False
        elif elec['x'] > 5.5:  # Out of bounds
            elec['active'] = False

    # Clean up inactive electrons
    electrons[:] = [e for e in electrons if e['active']]

    # Update current display
    if current > 0:
        current_text.set_text(f"Current: {current:.2f} µA")
    else:
        current_text.set_text("Current: 0.00 µA (stopped)")

    # ----- Draw Photons (Scatter plot) -----
    if hasattr(ax_left, 'photon_scatter'):
        ax_left.photon_scatter.remove()
    if photons:
        xs = [p['x'] for p in photons]
        ys = [p['y'] for p in photons]
        colors = [p['color'] for p in photons]
        ax_left.photon_scatter = ax_left.scatter(xs, ys, s=30, c=colors, alpha=0.8, edgecolors='black')
    else:
        ax_left.photon_scatter = ax_left.scatter([], [], s=30)

    # ----- Draw Electrons (Circles) -----
    # Remove old electron patches (only those with label 'electron')
    for child in ax_left.get_children():
        if isinstance(child, Circle) and child.get_label() == 'electron':
            child.remove()
    for elec in electrons:
        circ = Circle((elec['x'], elec['y']), 0.04, facecolor='yellow', edgecolor='black', label='electron')
        ax_left.add_patch(circ)

    # ----- Update Right-Side Theoretical Plot -----
    f_values = f_plot
    Vs_theory = (H * f_values / E_CHARGE) - phi_eV
    Vs_theory[Vs_theory < 0] = np.nan
    line.set_data(f_values / 1e15, Vs_theory)
    line.set_label(f"{metal_name} (φ={phi_eV:.2f} eV)")

    # Current operating point
    f_current = C / (wl_nm * 1e-9)
    Vs_current = (H * f_current / E_CHARGE) - phi_eV
    if Vs_current > 0:
        point.set_data([f_current / 1e15], [Vs_current])
        point.set_visible(True)
    else:
        point.set_visible(False)

    # Threshold frequency line
    f_threshold = phi_eV * E_CHARGE / H
    threshold_line.set_xdata([f_threshold / 1e15, f_threshold / 1e15])

    ax_right.legend(loc='upper left')
    ax_right.set_xlim(0.5, 2.0)

    # Return all updated artists for blit (if using blit=True, but we set blit=False here)
    return [light_beam, current_text, line, point, threshold_line] + ax_left.patches

# ---------- Start Animation ----------
if __name__ == "__main__":
    ani = animation.FuncAnimation(fig, update, frames=200, interval=30, blit=False)
    plt.show()