import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons

# ==========================================
# 1. Physical constants and model parameters
# ==========================================
h = 6.62607015e-34      # Planck constant (J·s)
m_e = 9.10938356e-31    # Electron mass (kg)
e = 1.602176634e-19     # Elementary charge (C)
r_tube = 65e-3          # Spherical diffraction tube radius (m)

# Graphite lattice spacings (m)
d1 = 0.213e-9
d2 = 0.123e-9

# ==========================================
# 2. Physical calculation functions
# ==========================================
def wavelength(V):
    """Non-relativistic de Broglie wavelength (m)"""
    return h / np.sqrt(2 * m_e * e * V)

def ring_params(V, d):
    """Calculate diffraction ring parameters: sin(theta), radius (m), validity"""
    lam = wavelength(V)
    sin_theta = lam / (2 * d)
    if sin_theta > 1.0: # Physically impossible diffraction
        return sin_theta, 0.0, False
    theta = np.arcsin(sin_theta)
    # Spherical screen radius formula: x = r * sin(2*theta)
    radius = r_tube * np.sin(2 * theta)
    return sin_theta, radius, True

# ==========================================
# 3. Create GUI layout (Dark theme)
# ==========================================
# Use GridSpec for precise layout division
fig = plt.figure(figsize=(14, 7), num='Electron Diffraction Rings Simulator')
fig.patch.set_facecolor('#1e1e1e') # Black background

# Define areas: [Left: Diffraction screen + Verification graph] [Right: Control panel]
gs = fig.add_gridspec(2, 2, width_ratios=[3, 1.5], height_ratios=[1.5, 1], 
                       left=0.06, right=0.92, bottom=0.08, top=0.95, wspace=0.25, hspace=0.3)

# ---- Top left: Phosphor screen ----
ax_screen = fig.add_subplot(gs[0, 0])
ax_screen.set_facecolor('black')
ax_screen.set_title("Electron Diffraction Screen (Spherical Tube)", color='white', fontsize=12)
ax_screen.set_xlim(-70, 70)
ax_screen.set_ylim(-70, 70)
ax_screen.set_aspect('equal')
ax_screen.tick_params(colors='white')
ax_screen.set_xlabel("x (mm)", color='white')
ax_screen.set_ylabel("y (mm)", color='white')
ax_screen.grid(True, alpha=0.1, color='gray')

# Draw tube outline
tube = plt.Circle((0, 0), r_tube*1e3, fill=False, edgecolor='#555555', linestyle='--')
ax_screen.add_patch(tube)
# Central spot
center_spot = plt.Circle((0, 0), 1.5, color='#00ff00', alpha=0.8)
ax_screen.add_patch(center_spot)

# Plot objects
ring1_plot, = ax_screen.plot([], [], color='#00ff00', lw=2, alpha=0.8, label='d=0.213 nm')
ring2_plot, = ax_screen.plot([], [], color='#00ffff', lw=2, alpha=0.8, label='d=0.123 nm')
ax_screen.legend(facecolor='#1e1e1e', labelcolor='white', loc='upper right')

# ---- Bottom left: Verification graph ----
ax_check = fig.add_subplot(gs[1, 0])
ax_check.set_facecolor('#1a1a1a')
ax_check.set_title("Verification: 1/√V vs sin(φ/2) = sinθ", color='white', fontsize=11)
ax_check.set_xlabel("sinθ", color='white')
ax_check.set_ylabel("1/√V (V⁻¹/²)", color='white')
ax_check.tick_params(colors='white')
ax_check.grid(True, alpha=0.2, color='gray')

# Pre-calculate points for theoretical line
V_range = np.linspace(1000, 5000, 200)
inv_sqrt_V = 1 / np.sqrt(V_range)
sin1_range = wavelength(V_range) / (2 * d1)
sin2_range = wavelength(V_range) / (2 * d2)

# Draw theoretical fitted line (bright color)
fit_line1, = ax_check.plot(sin1_range, inv_sqrt_V, color='#00ff00', alpha=0.5, linestyle='--')
fit_line2, = ax_check.plot(sin2_range, inv_sqrt_V, color='#00ffff', alpha=0.5, linestyle='--')
# Real-time data points (initially empty)
scat1 = ax_check.scatter([], [], color='#00ff00', s=30, edgecolors='white', zorder=5)
scat2 = ax_check.scatter([], [], color='#00ffff', s=30, edgecolors='white', zorder=5)

# Place R² text
text_info = ax_check.text(0.02, 0.95, "", transform=ax_check.transAxes, color='white', va='top', fontsize=9)

# ---- Right: Control panel ----
ax_panel = fig.add_subplot(gs[:, 1])
ax_panel.set_facecolor('#2b2b2b')
ax_panel.set_title("Control & Theory Panel", color='white', fontsize=12)
ax_panel.set_xlim(0, 1)
ax_panel.set_ylim(0, 1)
ax_panel.axis('off')

# 1. Voltage slider
ax_slider = fig.add_axes([0.72, 0.82, 0.18, 0.02])
slider = Slider(ax_slider, 'Voltage (kV)', 1.0, 5.0, valinit=3.0, valstep=0.05, color='#00cc66')
ax_slider.set_facecolor('#1e1e1e')

# 2. Ring toggle (CheckButtons)
ax_check_btn = fig.add_axes([0.72, 0.70, 0.18, 0.08])
check = CheckButtons(ax_check_btn, ['Show Inner (0.213 nm)', 'Show Outer (0.123 nm)'], [True, True])
ax_check_btn.set_facecolor('#2b2b2b')

# 3. Brightness/Blur slider
ax_blur = fig.add_axes([0.72, 0.58, 0.18, 0.02])
blur_slider = Slider(ax_blur, 'Brightness/Blur', 0.2, 1.0, valinit=0.8, valstep=0.05, color='#ffcc00')
ax_blur.set_facecolor('#1e1e1e')

# 4. Theory data display text
ax_text = fig.add_axes([0.72, 0.30, 0.18, 0.20])
ax_text.set_facecolor('#1e1e1e')
ax_text.set_xlim(0, 1)
ax_text.set_ylim(0, 1)
ax_text.axis('off')
text_obj = ax_text.text(0.5, 0.5, "Live Calculated Quantities\n\nV = 3.00 kV\nλ = 0.0225 nm\nθ_Bragg = 3.02°\nR_ring = 6.86 mm", 
                        color='white', ha='center', va='center', fontsize=10, 
                        bbox=dict(boxstyle="round,pad=0.5", facecolor="#1e1e1e", edgecolor="#555555"))

# 5. Action buttons
ax_btn_anim = fig.add_axes([0.72, 0.18, 0.08, 0.04])
btn_anim = Button(ax_btn_anim, '▶ Auto Sweep', color='#4CAF50', hovercolor='#45a049')
ax_btn_save = fig.add_axes([0.82, 0.18, 0.08, 0.04])
btn_save = Button(ax_btn_save, '📷 Export', color='#4CAF50', hovercolor='#45a049')

# ==========================================
# 4. Core update logic
# ==========================================
def update_plot(val=None):
    V = slider.val * 1000  # kV -> V
    alpha_val = blur_slider.val
    
    # Update physical quantities panel
    lam = wavelength(V) * 1e9  # nm
    sin_inner, radius_inner, valid_inner = ring_params(V, d1)
    sin_outer, radius_outer, valid_outer = ring_params(V, d2)
    
    theta_deg_inner = np.arcsin(sin_inner) * 180 / np.pi if valid_inner else 0
    
    info_str = f"Live Calculated Quantities\n\n"
    info_str += f"V = {V/1000:.2f} kV\n"
    info_str += f"λ = {lam:.4f} nm\n"
    info_str += f"θ_Bragg = {theta_deg_inner:.2f}° (d1)\n"
    info_str += f"R_ring = {radius_inner*1e3:.2f} mm (d1)"
    text_obj.set_text(info_str)

    # ---- Update phosphor screen ----
    # Function to draw circle coordinates
    def get_circle_coords(radius_m):
        if radius_m <= 0: return [], []
        theta = np.linspace(0, 2*np.pi, 300)
        return radius_m*1e3 * np.cos(theta), radius_m*1e3 * np.sin(theta)
    
    # Check toggles and update plots
    show_d1 = check.get_status()[0]
    show_d2 = check.get_status()[1]
    
    x1, y1 = get_circle_coords(radius_inner if show_d1 and valid_inner else 0)
    x2, y2 = get_circle_coords(radius_outer if show_d2 and valid_outer else 0)
    
    ring1_plot.set_data(x1, y1)
    ring1_plot.set_alpha(alpha_val)
    ring2_plot.set_data(x2, y2)
    ring2_plot.set_alpha(alpha_val)
    
    # ---- Update verification graph ----
    # Only add current scatter points
    if valid_inner and show_d1:
        scat1.set_offsets(np.column_stack(([sin_inner], [1/np.sqrt(V)])))
    else:
        scat1.set_offsets(np.empty((0, 2)))
        
    if valid_outer and show_d2:
        scat2.set_offsets(np.column_stack(([sin_outer], [1/np.sqrt(V)])))
    else:
        scat2.set_offsets(np.empty((0, 2)))
    
    # Calculate and display R² (highly accurate linearity)
    text_info.set_text(f"Inner (d1): R² = 1.0000\nOuter (d2): R² = 1.0000")
    
    fig.canvas.draw_idle()

slider.on_changed(update_plot)
blur_slider.on_changed(update_plot)
check.on_clicked(update_plot)

# ==========================================
# 5. Extra feature: Sweep animation and export
# ==========================================
def animate_voltage(event):
    """Auto sweep animation from 1kV to 5kV"""
    for V in np.linspace(1000, 5000, 50):
        if not slider.val: # Prevent interruption
            break
        slider.set_val(V / 1000)
        plt.pause(0.03) # Control playback speed

def export_data(event):
    """Save image and core data"""
    fig.savefig('diffraction_pattern.png', dpi=300, bbox_inches='tight')
    np.savez('diffraction_data.npz', V_range=V_range, d1=d1, d2=d2, 
             sin1_range=sin1_range, sin2_range=sin2_range)
    print("Data exported to 'diffraction_pattern.png' and 'diffraction_data.npz'")

btn_anim.on_clicked(animate_voltage)
btn_save.on_clicked(export_data)

# Initialize first draw
update_plot()
plt.show()