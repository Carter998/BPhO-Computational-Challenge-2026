import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ----------------------------------------------------------------------
# 1. Physical constants and parameters
# ----------------------------------------------------------------------
HC = 1240.0          # eV·nm
RYDBERG_E = 13.6     # Ground state energy magnitude (eV)
SERIES_NAMES = {1: 'Lyman', 2: 'Balmer', 3: 'Paschen', 4: 'Brackett', 5: 'Pfund'}
SERIES_COLORS = {1: 'red', 2: 'blue', 3: 'green', 4: 'orange', 5: 'purple'}

# ----------------------------------------------------------------------
# 2. Core data generation logic
# ----------------------------------------------------------------------
def generate_data(n_max, show_series):
    """Generate all possible emission lines based on n_max and selected series."""
    wavelengths = []    # nm
    energies = []       # eV
    n_high_list = []
    n_low_list = []
    
    for n_high in range(2, n_max + 1):
        for n_low in range(1, n_high):
            if n_low > 5 or not show_series.get(n_low, True):
                continue
            E_high = -RYDBERG_E / (n_high * n_high)
            E_low  = -RYDBERG_E / (n_low * n_low)
            photon_energy = E_high - E_low
            if photon_energy <= 0: continue
            wavelength = HC / photon_energy
            wavelengths.append(wavelength)
            energies.append(photon_energy)
            n_high_list.append(n_high)
            n_low_list.append(n_low)
    return wavelengths, energies, n_high_list, n_low_list

# ----------------------------------------------------------------------
# 3. Tkinter GUI construction
# ----------------------------------------------------------------------
root = tk.Tk()
root.title("Hydrogen Emission Spectrum - Bohr Model (Tkinter)")
root.geometry("1100x850")

# --- Top Control Panel ---
top_frame = tk.Frame(root, pady=10)
top_frame.pack(side=tk.TOP, fill=tk.X)

# 3.1 Slider for maximum initial quantum number n
tk.Label(top_frame, text="Maximum initial n:", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=10)
n_max_var = tk.IntVar(value=10)
n_slider = tk.Scale(top_frame, from_=2, to=20, orient=tk.HORIZONTAL, variable=n_max_var, length=200)
n_slider.pack(side=tk.LEFT, padx=10)

# 3.2 Checkboxes for series selection
series_vars = {k: tk.BooleanVar(value=True) for k in SERIES_NAMES}
tk.Label(top_frame, text="Show series:", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=20)
for n, name in SERIES_NAMES.items():
    tk.Checkbutton(top_frame, text=name, variable=series_vars[n]).pack(side=tk.LEFT, padx=5)

# 3.3 Reset view button
def reset_view():
    ax_spectrum.set_xlim(0, 10000)
    canvas.draw_idle()
tk.Button(top_frame, text="Reset View", command=reset_view, bg="#f0f0f0").pack(side=tk.LEFT, padx=20)

# --- Matplotlib Plot Area ---
fig = plt.Figure(figsize=(10, 6), dpi=100)
# Left: Energy levels (20% width), Right: Spectrum (80% width)
gs = fig.add_gridspec(1, 2, width_ratios=[1, 3])
ax_energy = fig.add_subplot(gs[0])
ax_spectrum = fig.add_subplot(gs[1])

canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)

# --- Bottom Information Panel ---
info_frame = tk.Frame(root, bd=1, relief=tk.SUNKEN, pady=5, padx=5)
info_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)
info_text = tk.StringVar(value="Click on any data point on the spectrum to see details...")
tk.Label(info_frame, textvariable=info_text, font=("Consolas", 10), justify=tk.LEFT).pack()

# ----------------------------------------------------------------------
# 4. Plotting and Interaction Logic
# ----------------------------------------------------------------------
# Store highlighted objects to clear them on next click
selected_objects = {"line": None, "point": None}

def update_plot(*args):
    """Update the chart based on slider value and checkbox states.
    Uses *args to safely accept both Scale command (1 arg) and trace_add (3 args)."""
    n_max = n_max_var.get()
    show_series = {k: v.get() for k, v in series_vars.items()}
    
    # Clear existing plots
    ax_spectrum.clear()
    ax_energy.clear()
    
    # Generate data
    wl, en, nh, nl = generate_data(n_max, show_series)
    
    # --- Draw Right Spectrum Plot ---
    ax_spectrum.set_title(f"Hydrogen photon emissions (n_i <= {n_max})", fontsize=12)
    ax_spectrum.set_xlabel("Wavelength (nm)", fontsize=11)
    ax_spectrum.set_ylabel("Photon Energy (eV)", fontsize=11)
    ax_spectrum.grid(True, linestyle='--', alpha=0.5)
    ax_spectrum.set_xlim(0, 10000)
    
    # Highlight visible region (400-700 nm)
    ax_spectrum.axvspan(400, 700, color='gray', alpha=0.15, label='Visible (400-700 nm)')
    ax_spectrum.text(550, ax_spectrum.get_ylim()[1]*0.95, 'Visible', rotation=90, ha='center', va='top', color='gray')

    # Plot series specific data points
    series_scatters = {}
    for n_low in SERIES_NAMES:
        idx = [i for i, n in enumerate(nl) if n == n_low]
        if idx:
            x_vals = [wl[i] for i in idx]
            y_vals = [en[i] for i in idx]
            sc = ax_spectrum.scatter(x_vals, y_vals, color=SERIES_COLORS[n_low], marker='x', s=40, label=SERIES_NAMES[n_low], picker=True, pickradius=5)
            
            # Store data in scatter object for pick_event callback
            sc._n_high = [nh[i] for i in idx]
            sc._n_low = [nl[i] for i in idx]
            sc._wl = [wl[i] for i in idx]
            sc._en = [en[i] for i in idx]
            sc._n_low_series = n_low
            series_scatters[n_low] = sc
            
            # Draw series limit line
            lim_wl = HC / (RYDBERG_E / (n_low * n_low))
            ax_spectrum.axvline(x=lim_wl, linestyle='--', color=SERIES_COLORS[n_low], alpha=0.4, linewidth=1.5)
            ax_spectrum.text(lim_wl, ax_spectrum.get_ylim()[1] * 0.8, f'{SERIES_NAMES[n_low]} limit', rotation=90, color=SERIES_COLORS[n_low], fontsize=8)
    
    ax_spectrum.legend(loc='upper right')
    
    # --- Draw Left Energy Level Diagram ---
    ax_energy.set_title("Energy Levels", fontsize=12)
    ax_energy.set_xlim(-0.5, 1.5)
    ax_energy.set_ylim(-RYDBERG_E - 0.5, 0.5)
    ax_energy.set_xticks([])
    ax_energy.spines['top'].set_visible(False)
    ax_energy.spines['right'].set_visible(False)
    ax_energy.spines['left'].set_visible(False)
    ax_energy.spines['bottom'].set_visible(False)
    
    for n in range(1, 7):
        E_n = -RYDBERG_E / (n * n)
        ax_energy.hlines(y=E_n, xmin=0.1, xmax=1, colors='gray', linestyle='-')
        ax_energy.text(1.05, E_n, f'n={n}', va='center', fontsize=10)
    
    # Label energy values
    ax_energy.text(-0.1, 0, '0', va='center', ha='right', fontsize=10)
    ax_energy.text(-0.1, -RYDBERG_E, '-13.6', va='center', ha='right', fontsize=10)
    ax_energy.text(-0.1, -RYDBERG_E/4, '-3.4', va='center', ha='right', fontsize=10)
    ax_energy.text(-0.1, -RYDBERG_E/9, '-1.51', va='center', ha='right', fontsize=10)

    # Clear previous highlight states
    selected_objects["line"] = None
    selected_objects["point"] = None
    info_text.set("Click on any data point on the spectrum to see details...")
    canvas.draw_idle()

# --- Mouse Click Event Handler ---
def on_pick(event):
    artist = event.artist
    if not hasattr(artist, '_n_high'): return
    
    idx = event.ind[0]
    n_high = artist._n_high[idx]
    n_low = artist._n_low[idx]
    wl = artist._wl[idx]
    en = artist._en[idx]
    series = SERIES_NAMES[artist._n_low_series]
    
    # 1. Update bottom info panel
    E_theory = (1/(n_low*n_low) - 1/(n_high*n_high)) * RYDBERG_E
    error_pct = abs(en - E_theory) / E_theory * 100
    
    info_str = (f"Transition: n_i = {n_high} -> n_f = {n_low} | Series: {series}\n"
                f"Photon energy: {en:.4f} eV\n"
                f"Wavelength: {wl:.2f} nm\n"
                f"Rydberg check: {E_theory:.4f} eV | Percentage difference: {error_pct:.2e} %")
    info_text.set(info_str)
    
    # 2. Clear previous highlight lines and points
    if selected_objects["line"] and selected_objects["line"] in ax_energy.lines:
        selected_objects["line"].remove()
    if selected_objects["point"] and selected_objects["point"] in ax_spectrum.collections:
        selected_objects["point"].remove()
        
    # 3. Draw new transition arrow on energy level diagram
    start_E = -RYDBERG_E / (n_high * n_high)
    end_E = -RYDBERG_E / (n_low * n_low)
    line = ax_energy.annotate("", xy=(0.5, end_E), xytext=(0.5, start_E),
                              arrowprops=dict(arrowstyle="->", color="blue", lw=2.5))
    ax_energy.text(0.55, (start_E + end_E)/2, f"photon\n{en:.3f} eV", color='blue', va='center', fontsize=9)
    
    # 4. Highlight the selected point on the spectrum
    point = ax_spectrum.scatter(wl, en, s=100, facecolor='none', edgecolor='black', linewidth=2)
    
    # Store objects for future cleanup
    selected_objects["line"] = line
    selected_objects["point"] = point
    
    canvas.draw_idle()

# Connect pick event
fig.canvas.mpl_connect('pick_event', on_pick)

# ----------------------------------------------------------------------
# 5. Control Bindings and Start
# ----------------------------------------------------------------------
# Bind slider and checkboxes. update_plot uses *args to safely handle different Tkinter callback signatures.
n_slider.config(command=update_plot)
for var in series_vars.values():
    var.trace_add("write", update_plot) 

# Initial plot
update_plot()
root.mainloop()