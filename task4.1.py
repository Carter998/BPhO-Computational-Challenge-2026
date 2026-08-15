import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons, Slider, Button

# Constants
h = 6.626e-34      # J·s
c = 3.0e8          # m/s
e = 1.602e-19      # C

# Work functions in eV (more metals)
metals = {
    "Cesium (Cs)": 2.14,
    "Sodium (Na)": 2.28,
    "Calcium (Ca)": 2.87,
    "Aluminum (Al)": 4.08,
    "Zinc (Zn)": 4.31,
    "Copper (Cu)": 4.70,
    "Silver (Ag)": 4.73,
    "Gold (Au)": 5.10,
    "Nickel (Ni)": 5.15,
    "Platinum (Pt)": 6.35,
}

# Default frequency range (Hz)
f_min = 1e14
f_max = 2e15

# Generate frequency array
freq = np.linspace(f_min, f_max, 500)

# Compute stopping voltage V_s = (h*f)/e - phi
def compute_Vs(f, phi_eV):
    Vs = (h * f / e) - phi_eV
    Vs[Vs < 0] = np.nan   # no emission below threshold
    return Vs

# Precompute data for all metals
data = {}
for metal, phi in metals.items():
    Vs = compute_Vs(freq, phi)
    data[metal] = {"phi": phi, "freq": freq, "Vs": Vs}

# Create figure and subplots
fig = plt.figure(num="Photoelectric Effect: Stopping Voltage vs Frequency & Wavelength", figsize=(12, 6))
ax1 = plt.subplot(121)   # Vs vs frequency
ax2 = plt.subplot(122)   # Vs vs wavelength

# Plot all metals initially (all checked)
lines_f = {}
lines_wl = {}
for metal, d in data.items():
    # Frequency plot
    lf, = ax1.plot(d["freq"], d["Vs"], label=metal, lw=2)
    lines_f[metal] = lf
    # Wavelength plot (convert frequency to wavelength in nm)
    wl = c / d["freq"] * 1e9   # nm
    lw, = ax2.plot(wl, d["Vs"], label=metal, lw=2)
    lines_wl[metal] = lw

# Axes labels and grids
ax1.set_xlabel("Frequency / Hz")
ax1.set_ylabel("Stopping voltage / V")
ax1.set_title("Stopping voltage vs frequency")
ax1.grid(True, linestyle='--', alpha=0.6)

ax2.set_xlabel("Wavelength / nm")
ax2.set_ylabel("Stopping voltage / V")
ax2.set_title("Stopping voltage vs wavelength")
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.invert_xaxis()   # longer wavelength = lower frequency

# Add universal slope line (h/e) on both axes
f_uni = np.linspace(f_min, f_max, 100)
Vs_uni = (h / e) * f_uni   # slope h/e, intercept 0
ax1.plot(f_uni, Vs_uni, 'k--', alpha=0.5, label="h/e slope")

# For wavelength, slope is -h*c/(e*lambda^2)? but we just draw reference line
# Actually we can draw a line with same physical meaning: Vs = h*c/(e*lambda) - phi
# but we'll skip for clarity; keep the same frequency reference line.

# Set limits
ax1.set_xlim(f_min, f_max)
ax1.set_ylim(-1, 8)
ax2.set_xlim(800, 100)   # wavelength from 800 nm down to 100 nm
ax2.set_ylim(-1, 8)

# Legend (only once, outside)
ax1.legend(loc='upper left', fontsize='small')
ax2.legend(loc='upper left', fontsize='small')

# ---- Interactive widgets ----
# Create axes for widgets (left side of figure)
plt.subplots_adjust(left=0.15, bottom=0.25)

# Checkboxes for metals
rax = plt.axes([0.02, 0.3, 0.12, 0.5])   # [left, bottom, width, height]
check = CheckButtons(rax, list(metals.keys()), [True]*len(metals))

# Slider for max frequency
sax = plt.axes([0.15, 0.1, 0.7, 0.03])
freq_slider = Slider(sax, 'Max frequency (Hz)', 1e14, 3e15, valinit=f_max, valfmt='%.1e')

# Button to reset view
bax = plt.axes([0.8, 0.05, 0.1, 0.04])
reset_button = Button(bax, 'Reset view', color='lightgray', hovercolor='0.8')

# Callback functions
def update_visibility(label):
    """Toggle visibility of a metal's lines."""
    visible = not lines_f[label].get_visible()
    lines_f[label].set_visible(visible)
    lines_wl[label].set_visible(visible)
    plt.draw()

check.on_clicked(update_visibility)

def update_freq_range(val):
    """Update x-axis limits based on slider value."""
    new_max = freq_slider.val
    ax1.set_xlim(f_min, new_max)
    # For wavelength, the corresponding min wavelength = c/new_max *1e9
    new_min_wl = c / new_max * 1e9
    ax2.set_xlim(800, new_min_wl)   # keep upper limit 800 nm
    plt.draw()

freq_slider.on_changed(update_freq_range)

def reset_view(event):
    """Reset x-axis limits and slider."""
    freq_slider.reset()
    ax1.set_xlim(f_min, f_max)
    ax2.set_xlim(800, 100)
    plt.draw()

reset_button.on_clicked(reset_view)

# Show the plot
plt.show()

ax1.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize='small')
ax2.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize='small')
plt.tight_layout()   #