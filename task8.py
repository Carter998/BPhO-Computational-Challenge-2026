import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import matplotlib.gridspec as gridspec

# ================= Physics Functions =================
def quantum_mismatch(theta_deg, phi_deg):
    """Quantum prediction: P_Q = sin²(θ - φ)"""
    return np.sin(np.deg2rad(theta_deg - phi_deg))**2

def classical_mismatch(theta_deg, phi_deg):
    """Classical local realistic model: P_C = 1 - cos²θ cos²φ - sin²θ sin²φ"""
    t = np.deg2rad(theta_deg)
    p = np.deg2rad(phi_deg)
    return 1 - np.cos(t)**2 * np.cos(p)**2 - np.sin(t)**2 * np.sin(p)**2

# ================= Setup Data for Heatmaps =================
theta_vals = np.linspace(0, 180, 181)
phi_vals = np.linspace(0, 180, 181)
Theta, Phi = np.meshgrid(theta_vals, phi_vals)

Q_grid = quantum_mismatch(Theta, Phi)
C_grid = classical_mismatch(Theta, Phi)

# ================= Create Figure =================
# Set a custom window title to replace "Figure 1"
fig = plt.figure(num="Quantum Cryptography Simulator", figsize=(14, 7.5))
# Use 2x2 grid, leave bottom space for absolute positioned widgets
gs = gridspec.GridSpec(2, 2, height_ratios=[1.5, 1.2])

# Row 0: Heatmaps
ax_q = fig.add_subplot(gs[0, 0])
ax_c = fig.add_subplot(gs[0, 1])

# Row 1: Schematic and Info
ax_schematic = fig.add_subplot(gs[1, 0])
ax_info = fig.add_subplot(gs[1, 1])

# ================= Draw Heatmaps =================
# Quantum Heatmap
im_q = ax_q.imshow(Q_grid, extent=[0, 180, 0, 180], origin='lower', aspect='auto', cmap='viridis')
ax_q.set_title(r'Quantum Mismatch: \(P_Q = \sin^2(\theta - \phi)\)', fontsize=12)
ax_q.set_xlabel(r'Alice angle \(\theta\) (deg)')
ax_q.set_ylabel(r'Bob angle \(\phi\) (deg)')
fig.colorbar(im_q, ax=ax_q, fraction=0.046, pad=0.02)

# Classical Heatmap
im_c = ax_c.imshow(C_grid, extent=[0, 180, 0, 180], origin='lower', aspect='auto', cmap='plasma')
ax_c.set_title(r'Classical Mismatch: \(P_C = 1 - \cos^2\theta\cos^2\phi - \sin^2\theta\sin^2\phi\)', fontsize=12)
ax_c.set_xlabel(r'Alice angle \(\theta\) (deg)')
ax_c.set_ylabel(r'Bob angle \(\phi\) (deg)')
fig.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.02)

# Initialize markers (Crosshairs and Points)
vline_q = ax_q.axvline(x=0, color='white', linestyle='--', alpha=0.6)
hline_q = ax_q.axhline(y=0, color='white', linestyle='--', alpha=0.6)
scat_q = ax_q.scatter([], [], color='black', s=60, edgecolors='white', zorder=10)

vline_c = ax_c.axvline(x=0, color='white', linestyle='--', alpha=0.6)
hline_c = ax_c.axhline(y=0, color='white', linestyle='--', alpha=0.6)
scat_c = ax_c.scatter([], [], color='white', s=60, edgecolors='black', zorder=10)

# ================= Schematic Drawing Function =================
def draw_schematic(theta_deg, phi_deg):
    ax_schematic.clear()
    ax_schematic.set_xlim(-1.8, 1.8)
    ax_schematic.set_ylim(-1.2, 1.2)
    ax_schematic.axis('off')
    
    # 1. Center Entangled Photons
    ax_schematic.arrow(0, -0.3, 0, 0.6, head_width=0.1, head_length=0.1, fc='red', ec='red', lw=2)
    ax_schematic.text(0, 0.75, "Entangled\nPhotons", ha='center', va='center', color='red', fontweight='bold')
    
    # 2. Alice Detector (Left, Green)
    origin_a = (-1.0, 0)
    theta_rad = np.deg2rad(theta_deg)
    x_axis = np.array([np.cos(theta_rad), np.sin(theta_rad)])
    y_axis = np.array([-np.sin(theta_rad), np.cos(theta_rad)])
    
    ax_schematic.arrow(origin_a[0], origin_a[1], x_axis[0], x_axis[1], head_width=0.08, head_length=0.15, fc='green', ec='green', lw=2)
    ax_schematic.arrow(origin_a[0], origin_a[1], y_axis[0], y_axis[1], head_width=0.08, head_length=0.15, fc='green', ec='green', lw=2)
    ax_schematic.text(origin_a[0] + x_axis[0] + 0.1, origin_a[1] + x_axis[1], r'\(X_A\)', color='green', fontweight='bold')
    ax_schematic.text(origin_a[0] + y_axis[0] + 0.05, origin_a[1] + y_axis[1] + 0.05, r'\(Y_A\)', color='green', fontweight='bold')
    ax_schematic.text(origin_a[0], -1.1, "Alice (θ)", ha='center', color='green', fontweight='bold')
    
    ax_schematic.plot([origin_a[0], origin_a[0]], [0, 0.8], color='green', linestyle='--', alpha=0.3)
    arc_theta = np.linspace(0, theta_rad, 20)
    ax_schematic.plot(origin_a[0] + 0.3*np.cos(arc_theta), 0.3*np.sin(arc_theta), color='green', lw=1)
    ax_schematic.text(origin_a[0] + 0.2, 0.2, r'\(\theta\)', color='green')

    # 3. Bob Detector (Right, Blue)
    origin_b = (1.0, 0)
    phi_rad = np.deg2rad(phi_deg)
    x_axis_b = np.array([np.cos(phi_rad), np.sin(phi_rad)])
    y_axis_b = np.array([-np.sin(phi_rad), np.cos(phi_rad)])
    
    ax_schematic.arrow(origin_b[0], origin_b[1], x_axis_b[0], x_axis_b[1], head_width=0.08, head_length=0.15, fc='royalblue', ec='royalblue', lw=2)
    ax_schematic.arrow(origin_b[0], origin_b[1], y_axis_b[0], y_axis_b[1], head_width=0.08, head_length=0.15, fc='royalblue', ec='royalblue', lw=2)
    ax_schematic.text(origin_b[0] + x_axis_b[0] + 0.1, origin_b[1] + x_axis_b[1], r'\(X_B\)', color='royalblue', fontweight='bold')
    ax_schematic.text(origin_b[0] + y_axis_b[0] + 0.05, origin_b[1] + y_axis_b[1] + 0.05, r'\(Y_B\)', color='royalblue', fontweight='bold')
    ax_schematic.text(origin_b[0], -1.1, "Bob (φ)", ha='center', color='royalblue', fontweight='bold')
    
    ax_schematic.plot([origin_b[0], origin_b[0]], [0, 0.8], color='royalblue', linestyle='--', alpha=0.3)
    arc_phi = np.linspace(0, phi_rad, 20)
    ax_schematic.plot(origin_b[0] - 0.3*np.cos(arc_phi), 0.3*np.sin(arc_phi), color='royalblue', lw=1)
    ax_schematic.text(origin_b[0] - 0.25, 0.2, r'\(\phi\)', color='royalblue')

# ================= Update Callback Function =================
def update(val):
    theta = slider_a.val
    phi = slider_b.val
    
    # 1. Update Heatmap Markers
    vline_q.set_xdata([theta])
    hline_q.set_ydata([phi])
    scat_q.set_offsets([[theta, phi]])
    
    vline_c.set_xdata([theta])
    hline_c.set_ydata([phi])
    scat_c.set_offsets([[theta, phi]])
    
    # 2. Update Schematic
    draw_schematic(theta, phi)
    
    # 3. Calculate Probabilities
    delta = abs(theta - phi)
    p_q = quantum_mismatch(theta, phi)
    p_c = classical_mismatch(theta, phi)
    
    # 4. Update Info Panel
    ax_info.clear()
    ax_info.axis('off')
    
    info_text = (
        f"Current Parameters:\n"
        f"Alice angle θ = {theta:.1f}° | Bob angle φ = {phi:.1f}°\n"
        f"Relative angle Δθ = |θ - φ| = {delta:.1f}°\n\n"
        f"Quantum Mismatch (QKD prediction):   P_Q(θ, φ) = {p_q:.4f}\n"
        f"Classical Mismatch (Local Realism):  P_C(θ, φ) = {p_c:.4f}\n\n"
        r"$\bullet$ Key Feature (Bell's Inequality):"
        r" At $\Delta\theta = 22.5^{\circ}$, $P_Q \approx 0.146$ while $P_C \approx 0.250$."
        r" The large deviation allows QKD to detect eavesdroppers!"
    )
    ax_info.text(0.05, 0.5, info_text, ha='left', va='center', fontsize=11, fontfamily='monospace')
    
    fig.canvas.draw_idle()

# ================= Controls & Sliders (Absolute positioning) =================
# Reserve bottom space
plt.subplots_adjust(bottom=0.15)

# Slider positions: [left, bottom, width, height]
ax_slider_a = plt.axes([0.1, 0.06, 0.35, 0.03]) 
ax_slider_b = plt.axes([0.55, 0.06, 0.35, 0.03])
# Button position
ax_reset_btn = plt.axes([0.85, 0.06, 0.1, 0.05])

# Create widgets
slider_a = Slider(ax_slider_a, r"Alice \(\theta\)", 0, 180, valinit=0, valstep=0.5, color='green')
slider_b = Slider(ax_slider_b, r"Bob \(\phi\)", 0, 180, valinit=22.5, valstep=0.5, color='royalblue')

# One-click reset to Bell extreme point (22.5 deg)
def reset_to_bell(event):
    slider_a.set_val(0)
    slider_b.set_val(22.5)

btn_bell = Button(ax_reset_btn, r'Bell Test (0°,22.5°)', color='lightgoldenrodyellow')
btn_bell.on_clicked(reset_to_bell)

slider_a.on_changed(update)
slider_b.on_changed(update)

# Initial render
update(0)

plt.suptitle("Quantum Cryptography: Entangled Photon Mismatch Visual Calculator", fontsize=16)
plt.show()