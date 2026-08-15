import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import tkinter as tk
from tkinter import ttk

# ======================== Physical Constants =========================
H = 6.626e-34          # Planck constant (J·s)
C = 3.0e8              # Speed of light (m/s)
K_B = 1.381e-23        # Boltzmann constant (J/K)
R = 8.314              # Molar gas constant (J/mol·K)
B_WIEN = 2.897e-3      # Wien's displacement constant (m·K)

# ======================== Physics Functions =========================
def planck(lam, T):
    """
    Planck's law: spectral intensity per unit wavelength (W·m^-3·sr^-1).
    lam: wavelength (m), T: temperature (K).
    """
    # Avoid division by zero / overflow in exp
    exponent = H * C / (lam * K_B * T)
    # Clip exponent to avoid overflow (exp(>700) is fine, but we keep safe)
    exponent = np.clip(exponent, 0, 700)
    return (2 * H * C**2) / (lam**5 * (np.exp(exponent) - 1))

def einstein_cv(T, theta_E):
    """
    Einstein molar heat capacity (J/mol·K).
    T: temperature (K), theta_E: Einstein characteristic temperature (K).
    """
    x = theta_E / T
    x = np.clip(x, 0, 700)  # Prevent overflow in exp
    return 3 * R * (x**2 * np.exp(x)) / (np.exp(x) - 1)**2

# ======================== Main Application ==========================
class IntegratedPhysicsApp:
    def __init__(self, root):
        self.root = root
        root.title("Blackbody & Einstein Heat Capacity")
        root.geometry("1200x750")

        # Notebook (tabs)
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill='both', expand=True)

        # Create tabs
        self.create_bb_tab()
        self.create_einstein_tab()

    # ----------- Tab 1: Blackbody Radiation -----------
    def create_bb_tab(self):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Blackbody Radiation")

        # Left: Plot area
        plot_frame = ttk.Frame(frame)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.bb_fig, self.bb_ax = plt.subplots(figsize=(7, 5))
        self.bb_canvas = FigureCanvasTkAgg(self.bb_fig, master=plot_frame)
        self.bb_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Matplotlib toolbar
        toolbar = NavigationToolbar2Tk(self.bb_canvas, plot_frame)
        toolbar.update()
        self.bb_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Right: Controls
        control_frame = ttk.Frame(frame, width=350, padding=10)
        control_frame.pack(side=tk.RIGHT, fill=tk.Y)

        # Temperature list management
        ttk.Label(control_frame, text="Temperatures (K):", font=('Arial', 12, 'bold')).pack(anchor='w')

        temp_input_frame = ttk.Frame(control_frame)
        temp_input_frame.pack(fill='x', pady=5)
        self.bb_temp_entry = ttk.Entry(temp_input_frame, width=10)
        self.bb_temp_entry.pack(side=tk.LEFT, padx=(0,5))
        ttk.Button(temp_input_frame, text="Add", command=self.bb_add_temp).pack(side=tk.LEFT)

        self.bb_listbox = tk.Listbox(control_frame, height=6, selectmode=tk.SINGLE)
        self.bb_listbox.pack(fill='x', pady=5)

        btn_frame = ttk.Frame(control_frame)
        btn_frame.pack(fill='x')
        ttk.Button(btn_frame, text="Remove Selected", command=self.bb_remove_temp).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Reset", command=self.bb_reset).pack(side=tk.LEFT, padx=2)

        # Visible range checkbox
        self.bb_show_visible = tk.BooleanVar(value=True)
        ttk.Checkbutton(control_frame, text="Shade visible range (380-750 nm)",
                        variable=self.bb_show_visible, command=self.bb_update_plot).pack(anchor='w', pady=10)

        # Wien validation table
        ttk.Label(control_frame, text="Wien's Displacement Validation", font=('Arial', 11, 'bold')).pack(anchor='w', pady=(10,5))
        table_frame = ttk.Frame(control_frame)
        table_frame.pack(fill='x')
        headers = ["T (K)", "Num Peak (nm)", "Wien Peak (nm)", "Diff (%)"]
        for i, h in enumerate(headers):
            ttk.Label(table_frame, text=h, font=('Arial', 9, 'bold'), relief='ridge', anchor='center').grid(row=0, column=i, sticky='ew', padx=1)
        self.bb_table_labels = []
        for r in range(1, 7):  # Max 6 rows
            row_labels = []
            for c in range(4):
                lbl = ttk.Label(table_frame, text="", relief='ridge', anchor='center')
                lbl.grid(row=r, column=c, sticky='ew', padx=1)
                row_labels.append(lbl)
            self.bb_table_labels.append(row_labels)

        # Pre-populate with some temperatures
        self.bb_temperatures = [3000, 4000, 5000, 6000]
        self.bb_update_listbox()
        self.bb_update_plot()

    def bb_add_temp(self):
        try:
            val = int(self.bb_temp_entry.get())
            if val <= 0:
                return
            if val not in self.bb_temperatures:
                self.bb_temperatures.append(val)
                self.bb_temperatures.sort()
                self.bb_update_listbox()
                self.bb_update_plot()
            self.bb_temp_entry.delete(0, tk.END)
        except ValueError:
            pass

    def bb_remove_temp(self):
        selection = self.bb_listbox.curselection()
        if selection:
            idx = selection[0]
            del self.bb_temperatures[idx]
            self.bb_update_listbox()
            self.bb_update_plot()

    def bb_reset(self):
        self.bb_temperatures = [3000, 4000, 5000, 6000]
        self.bb_update_listbox()
        self.bb_update_plot()

    def bb_update_listbox(self):
        self.bb_listbox.delete(0, tk.END)
        for t in self.bb_temperatures:
            self.bb_listbox.insert(tk.END, f"{t} K")

    def bb_update_plot(self):
        self.bb_ax.clear()
        lam = np.linspace(100e-9, 3000e-9, 2000)
        lam_nm = lam * 1e9

        # Plot each temperature
        for T in self.bb_temperatures:
            intensity = planck(lam, T)
            self.bb_ax.plot(lam_nm, intensity, linewidth=2, label=f"{T} K")

        # Visible range shading
        if self.bb_show_visible.get():
            self.bb_ax.axvspan(380, 750, alpha=0.2, color='yellow', label='Visible range')

        self.bb_ax.set_xlabel("Wavelength (nm)", fontsize=11)
        self.bb_ax.set_ylabel("Spectral Intensity (W·m⁻³·sr⁻¹)", fontsize=11)
        self.bb_ax.set_title("Planck Blackbody Spectra", fontsize=13)
        self.bb_ax.legend(fontsize=9)
        self.bb_ax.grid(True, linestyle='--', alpha=0.4)
        self.bb_ax.set_xlim(100, 3000)

        # Update Wien table
        self.update_wien_table(lam, lam_nm)

        self.bb_canvas.draw_idle()

    def update_wien_table(self, lam, lam_nm):
        # Clear previous table entries
        for row in self.bb_table_labels:
            for lbl in row:
                lbl.config(text="")

        wien_b = 2.897e-3  # m·K
        for i, T in enumerate(self.bb_temperatures):
            if i >= 6:
                break
            intensity = planck(lam, T)
            # Find numerical peak
            idx_max = np.argmax(intensity)
            peak_nm = lam_nm[idx_max]
            wien_peak_nm = (wien_b / T) * 1e9
            diff = abs(peak_nm - wien_peak_nm) / wien_peak_nm * 100

            self.bb_table_labels[i][0].config(text=f"{T}")
            self.bb_table_labels[i][1].config(text=f"{peak_nm:.2f}")
            self.bb_table_labels[i][2].config(text=f"{wien_peak_nm:.2f}")
            self.bb_table_labels[i][3].config(text=f"{diff:.4f}")

    # ----------- Tab 2: Einstein Heat Capacity -----------
    def create_einstein_tab(self):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Einstein Heat Capacity")

        # Left: Plot
        plot_frame = ttk.Frame(frame)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.ein_fig, self.ein_ax = plt.subplots(figsize=(7, 5))
        self.ein_canvas = FigureCanvasTkAgg(self.ein_fig, master=plot_frame)
        self.ein_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.ein_canvas, plot_frame)
        toolbar.update()
        self.ein_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Right: Controls
        control_frame = ttk.Frame(frame, width=300, padding=10)
        control_frame.pack(side=tk.RIGHT, fill=tk.Y)

        ttk.Label(control_frame, text="Crystal Materials", font=('Arial', 12, 'bold')).pack(anchor='w')

        # Preset materials
        self.ein_materials = {}  # name -> theta_E
        self.ein_checks = {}

        def make_material_check(name, theta):
            var = tk.BooleanVar(value=False)
            cb = ttk.Checkbutton(control_frame, text=f"{name} (θ_E={theta} K)", variable=var,
                                 command=self.ein_update_plot)
            cb.pack(anchor='w', pady=2)
            self.ein_checks[name] = var
            self.ein_materials[name] = theta

        make_material_check("Gold (Au)", 170)
        make_material_check("Copper (Cu)", 340)
        make_material_check("Iron (Fe)", 470)

        # Custom theta entry
        ttk.Label(control_frame, text="Custom θ_E (K):", font=('Arial', 10)).pack(anchor='w', pady=(10,2))
        custom_frame = ttk.Frame(control_frame)
        custom_frame.pack(fill='x')
        self.ein_custom_entry = ttk.Entry(custom_frame, width=12)
        self.ein_custom_entry.pack(side=tk.LEFT, padx=(0,5))
        ttk.Button(custom_frame, text="Add Custom", command=self.ein_add_custom).pack(side=tk.LEFT)

        self.ein_custom_listbox = tk.Listbox(control_frame, height=4)
        self.ein_custom_listbox.pack(fill='x', pady=5)
        ttk.Button(control_frame, text="Remove Selected Custom", command=self.ein_remove_custom).pack(anchor='w')

        # Pre-select some to show demo
        self.ein_checks["Gold (Au)"].set(True)
        self.ein_checks["Copper (Cu)"].set(True)
        self.ein_checks["Iron (Fe)"].set(True)
        self.ein_update_plot()

    def ein_add_custom(self):
        try:
            theta = float(self.ein_custom_entry.get())
            if theta <= 0:
                return
            self.ein_custom_listbox.insert(tk.END, f"θ_E = {theta} K")
            self.ein_custom_entry.delete(0, tk.END)
            self.ein_update_plot()
        except ValueError:
            pass

    def ein_remove_custom(self):
        selection = self.ein_custom_listbox.curselection()
        if selection:
            self.ein_custom_listbox.delete(selection[0])
            self.ein_update_plot()

    def ein_update_plot(self):
        self.ein_ax.clear()
        T = np.linspace(1, 1000, 1000)

        # Plot preset materials
        for name, var in self.ein_checks.items():
            if var.get():
                theta = self.ein_materials[name]
                self.ein_ax.plot(T, einstein_cv(T, theta), linewidth=2, label=name)

        # Plot custom entries
        customs = self.ein_custom_listbox.get(0, tk.END)
        for entry in customs:
            try:
                theta = float(entry.split('=')[1].split('K')[0].strip())
                self.ein_ax.plot(T, einstein_cv(T, theta), linewidth=2, linestyle='--', label=f"θ_E={theta}K")
            except:
                pass

        # Dulong-Petit limit
        self.ein_ax.axhline(y=3*R, color='red', linestyle=':', alpha=0.7, label='Dulong-Petit limit (3R)')

        self.ein_ax.set_xlabel("Temperature (K)", fontsize=11)
        self.ein_ax.set_ylabel("Molar Heat Capacity (J/mol·K)", fontsize=11)
        self.ein_ax.set_title("Einstein Model of Heat Capacity", fontsize=13)
        self.ein_ax.legend(fontsize=9)
        self.ein_ax.grid(True, linestyle='--', alpha=0.4)
        self.ein_ax.set_xlim(0, 1000)
        self.ein_ax.set_ylim(0, 3*R*1.1)

        self.ein_canvas.draw_idle()


# ======================== Run the App ==========================
if __name__ == "__main__":
    root = tk.Tk()
    app = IntegratedPhysicsApp(root)
    root.mainloop()