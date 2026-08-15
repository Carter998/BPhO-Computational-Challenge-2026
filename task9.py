import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import matplotlib.patches as patches
# Use inset_axes to perfectly place sliders inside the control panel
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# ---------- Constants ----------
MEC2 = 511.0            # Electron rest energy in keV
HC_NM = 1.24            # Planck constant * speed of light (keV * nm)
THETA_DEG = np.linspace(0, 180, 500)  # Photon scattering angle array
THETA_RAD = np.deg2rad(THETA_DEG)

# ---------- Physics Computation Functions ----------
def get_fractional_shift(E_keV, theta_rad):
    """
    Calculate the fractional wavelength shift Δλ/λ.
    Formula: Δλ/λ = (E / mec2) * (1 - cosθ)
    """
    return (E_keV / MEC2) * (1 - np.cos(theta_rad))

def get_electron_speed(E_keV, theta_rad):
    """
    Calculate the recoil electron speed v/c.
    """
    alpha = E_keV / MEC2
    # Scattered photon energy E'
    E_prime = E_keV / (1 + alpha * (1 - np.cos(theta_rad)))
    K = E_keV - E_prime                     # Electron Kinetic Energy
    gamma = 1 + K / MEC2                    # Lorentz factor
    v_c = np.sqrt(1 - 1 / gamma**2)         # Speed as fraction of c
    return v_c

def get_electron_angle(E_keV, theta_rad):
    """
    Calculate the recoil electron angle φ in radians.
    Formula: tan(φ) = sin(θ) / [(1+α)(1-cosθ)]
    """
    alpha = E_keV / MEC2
    # Add 1e-12 to avoid division by zero at θ = 0
    tan_phi = np.sin(theta_rad) / ((1 + alpha) * (1 - np.cos(theta_rad)) + 1e-12)
    phi = np.arctan(tan_phi)
    # Returns the absolute value since φ is physically between 0 and π/2
    return np.abs(phi)

# ---------- Setup the Interactive Plot ----------
# Set a non-default window title (avoiding "Figure 1")
fig = plt.figure(num="Compton Scattering Interactive Model", figsize=(15, 9))

# GridSpec layout: 3 rows, 2 columns. Left column is for the control panel.
gs = fig.add_gridspec(3, 2, width_ratios=[1, 2.5], height_ratios=[1, 1, 1])

# --- Left Column: Control & Info Panel ---
ax_ctrl = fig.add_subplot(gs[:, 0])
ax_ctrl.set_xlim(0, 1)
ax_ctrl.set_ylim(0, 1)
ax_ctrl.axis('off')  # Turn off the axis lines and ticks

# Draw a grey background box for the panel
rect = patches.Rectangle((0.02, 0.02), 0.96, 0.96, linewidth=2, 
                          edgecolor='#cccccc', facecolor='#f9f9f9', zorder=0)
ax_ctrl.add_patch(rect)

# Panel Title
ax_ctrl.text(0.5, 0.95, "Control & Theory Panel", ha='center', va='center', 
             fontsize=14, fontweight='bold', color='#333333')

# ---------- Sliders embedded inside the control panel ----------
# Fixed the overlap issue: reduced height to 0.03 and adjusted y-positions
ax_E_slider = ax_ctrl.inset_axes([0.1, 0.86, 0.8, 0.03], transform=ax_ctrl.transAxes)
ax_theta_slider = ax_ctrl.inset_axes([0.1, 0.50, 0.8, 0.03], transform=ax_ctrl.transAxes)

# Create Sliders
slider_E = Slider(ax_E_slider, 'Energy (keV)', 1, 1000, valinit=100, valstep=1)
slider_theta = Slider(ax_theta_slider, 'Theta (deg)', 0, 180, valinit=90, valstep=1)

# ---------- Text Information ----------
# Add Theory Equation Reference
ax_ctrl.text(0.05, 0.83, "Key Equations:", fontsize=11, fontweight='bold')
ax_ctrl.text(0.05, 0.79, "Δλ = λ_c (1 - cosθ)", fontsize=10, color='#444444')
ax_ctrl.text(0.05, 0.75, "λ_c = h / m_e c = 0.002426 nm", fontsize=10, color='#444444')
ax_ctrl.text(0.05, 0.71, "E' = E / [1 + α(1 - cosθ)]", fontsize=10, color='#444444')
ax_ctrl.text(0.05, 0.67, "φ = arctan[sinθ / ((1+α)(1-cosθ))]", fontsize=10, color='#444444')

# Dynamic Information Output Text
ax_ctrl.text(0.05, 0.42, "---- Current Values ----", fontsize=11, fontweight='bold', color='#333333')
info_text = ax_ctrl.text(0.05, 0.37, "Loading...", fontsize=11, 
                          verticalalignment='top', linespacing=1.6)

# --- Right Column: Three Graphs ---
ax1 = fig.add_subplot(gs[0, 1])
ax2 = fig.add_subplot(gs[1, 1])
ax3 = fig.add_subplot(gs[2, 1])

# Initial Data for plotting
E_INIT = slider_E.val
y1_init = get_fractional_shift(E_INIT, THETA_RAD)
y2_init = get_electron_speed(E_INIT, THETA_RAD)
y3_init = np.rad2deg(get_electron_angle(E_INIT, THETA_RAD))

# Plot Lines
line1, = ax1.plot(THETA_DEG, y1_init, 'b-', lw=2, label='Δλ/λ')
line2, = ax2.plot(THETA_DEG, y2_init, 'g-', lw=2, label='v/c')
line3, = ax3.plot(THETA_DEG, y3_init, '#D9534F', lw=2, label='φ')

# Plot Marker Points (To indicate current Theta selection)
point1, = ax1.plot([], [], 'ro', markersize=6, zorder=10)
point2, = ax2.plot([], [], 'ro', markersize=6, zorder=10)
point3, = ax3.plot([], [], 'ro', markersize=6, zorder=10)

# Styling Graph 1
ax1.set_xlabel('Photon scattering angle θ (deg)')
ax1.set_ylabel('Δλ / λ')
ax1.set_title('Fractional wavelength shift Δλ/λ')
ax1.set_xlim(0, 180)
ax1.set_ylim(0, 0.8) 
ax1.grid(True, alpha=0.3)

# Styling Graph 2
ax2.set_xlabel('Photon scattering angle θ (deg)')
ax2.set_ylabel('v / c')
ax2.set_title('Electron recoil speed v/c')
ax2.set_xlim(0, 180)
ax2.set_ylim(0, 1)
ax2.grid(True, alpha=0.3)

# Styling Graph 3
ax3.set_xlabel('Photon scattering angle θ (deg)')
ax3.set_ylabel('Electron recoil angle φ (deg)')
ax3.set_title('Electron recoil angle φ')
ax3.set_xlim(0, 180)
ax3.set_ylim(0, 90)
ax3.grid(True, alpha=0.3)

plt.subplots_adjust(left=0.1, bottom=0.05, right=0.95, top=0.95, wspace=0.25, hspace=0.35)

# ---------- Update Function ----------
def update(val):
    # Get current slider values
    E = slider_E.val
    theta_val = slider_theta.val
    theta_rad_val = np.deg2rad(theta_val)
    
    # Find the closest index for the selected theta
    idx = np.argmin(np.abs(THETA_DEG - theta_val))
    
    # Update Y data for the curves
    y1 = get_fractional_shift(E, THETA_RAD)
    y2 = get_electron_speed(E, THETA_RAD)
    y3 = np.rad2deg(get_electron_angle(E, THETA_RAD))
    
    line1.set_ydata(y1)
    line2.set_ydata(y2)
    line3.set_ydata(y3)
    
    # Update marker points to the selected theta
    point1.set_data([theta_val], [y1[idx]])
    point2.set_data([theta_val], [y2[idx]])
    point3.set_data([theta_val], [y3[idx]])
    
    # ---------- Update Left Control Panel Text ----------
    # Calculate specific quantities for the selected angle
    lambda_0_nm = HC_NM / E
    delta_frac = y1[idx]
    lambda_prime_nm = lambda_0_nm * (1 + delta_frac)
    E_prime_keV = HC_NM / lambda_prime_nm
    KE_e_keV = E - E_prime_keV
    v_c = y2[idx]
    phi_deg = y3[idx]
    
    info_str = (
        f"Photon Energy E: {E:.1f} keV\n"
        f"Scattering Angle θ: {theta_val:.1f}°\n"
        f"Incident Wavelength λ: {lambda_0_nm:.4f} nm\n"
        f"Scattered Wavelength λ': {lambda_prime_nm:.4f} nm\n"
        f"Fractional Shift Δλ/λ: {delta_frac:.5f}\n"
        f"Scattered Photon E': {E_prime_keV:.2f} keV\n"
        f"Electron KE K: {KE_e_keV:.2f} keV\n"
        f"Electron Speed v/c: {v_c:.5f}\n"
        f"Electron Recoil Angle φ: {phi_deg:.2f}°"
    )
    info_text.set_text(info_str)
    
    # Redraw canvas
    fig.canvas.draw_idle()

# Connect Sliders to the update function
slider_E.on_changed(update)
slider_theta.on_changed(update)

# Trigger initial update to populate data
update(None)

# Show the interactive window
plt.show()