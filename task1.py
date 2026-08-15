import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk
import csv

class RandomWalkGUI:
    """
    Interactive 2D Random Walk Simulator with Tkinter GUI
    """
    
    def __init__(self, root):
        self.root = root
        self.root.title("2D Random Walk Simulator")
        self.root.geometry("1120x820")   # 稍稍加宽，避免文字截断
        
        # Default parameters
        self.step_size = tk.DoubleVar(value=5.0)
        self.num_steps = tk.IntVar(value=300)
        self.num_walkers = tk.IntVar(value=10)
        self.current_step = tk.IntVar(value=0)
        self.is_playing = False
        
        # Data storage
        self.positions = None
        
        self.setup_gui()
        
    def setup_gui(self):
        """Build the user interface"""
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left: Control panel (宽度稍微加宽)
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding=10)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # ------------------- Step Size slider -------------------
        ttk.Label(control_frame, text="Step Size:").grid(row=0, column=0, sticky='w', pady=5)
        
        # 滑块
        step_scale = ttk.Scale(control_frame, from_=0.5, to=10.0, 
                               variable=self.step_size, orient=tk.HORIZONTAL, length=200)
        step_scale.grid(row=0, column=1, pady=5)
        # 滑块拖动时更新显示标签
        step_scale.configure(command=self.update_step_label)
        
        # 显示标签（用StringVar格式化）
        self.step_label_text = tk.StringVar()
        self.step_label_text.set(f"{self.step_size.get():.1f}")
        ttk.Label(control_frame, textvariable=self.step_label_text, width=5).grid(row=0, column=2, padx=5)
        
        # ------------------- Number of Steps slider -------------------
        ttk.Label(control_frame, text="Number of Steps:").grid(row=1, column=0, sticky='w', pady=5)
        ttk.Scale(control_frame, from_=10, to=500, variable=self.num_steps,
                  orient=tk.HORIZONTAL, length=200).grid(row=1, column=1, pady=5)
        ttk.Label(control_frame, textvariable=self.num_steps, width=5).grid(row=1, column=2, padx=5)
        
        # ------------------- Number of Walkers slider -------------------
        ttk.Label(control_frame, text="Number of Walkers:").grid(row=2, column=0, sticky='w', pady=5)
        ttk.Scale(control_frame, from_=1, to=50, variable=self.num_walkers,
                  orient=tk.HORIZONTAL, length=200).grid(row=2, column=1, pady=5)
        ttk.Label(control_frame, textvariable=self.num_walkers, width=5).grid(row=2, column=2, padx=5)
        
        # ------------------- Buttons (Run / Reset) -------------------
        button_frame = ttk.Frame(control_frame)
        button_frame.grid(row=3, column=0, columnspan=3, pady=15)
        # 加大按钮宽度，防止文字截断
        ttk.Button(button_frame, text="▶ Run Simulation", 
                   command=self.run_simulation, width=16).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="↺ Reset", 
                   command=self.reset_simulation, width=10).pack(side=tk.LEFT, padx=5)
        
        # ------------------- Animation Control -------------------
        ttk.Label(control_frame, text="Animation Control:").grid(row=4, column=0, columnspan=3, pady=(10,5))
        
        step_frame = ttk.Frame(control_frame)
        step_frame.grid(row=5, column=0, columnspan=3, pady=5)
        
        ttk.Button(step_frame, text="◄◄", width=3, 
                   command=lambda: self.animate_step(-10)).pack(side=tk.LEFT, padx=2)
        ttk.Button(step_frame, text="◄", width=3, 
                   command=lambda: self.animate_step(-1)).pack(side=tk.LEFT, padx=2)
        ttk.Label(step_frame, textvariable=self.current_step, width=6, 
                  font=('Courier', 10, 'bold')).pack(side=tk.LEFT)
        ttk.Button(step_frame, text="►", width=3,
                   command=lambda: self.animate_step(1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(step_frame, text="►►", width=3,
                   command=lambda: self.animate_step(10)).pack(side=tk.LEFT, padx=2)
        
        self.play_button = ttk.Button(step_frame, text="▶▶ Play", width=6,
                                      command=self.toggle_auto_play)
        self.play_button.pack(side=tk.LEFT, padx=5)
        
        # ------------------- Export Data button -------------------
        ttk.Button(control_frame, text="💾 Export Data", 
                   command=self.export_data, width=20).grid(row=6, column=0, columnspan=3, pady=10)
        
        # ------------------- Statistics display -------------------
        self.stats_text = tk.Text(control_frame, height=14, width=40, font=('Courier', 9))
        self.stats_text.grid(row=7, column=0, columnspan=3, pady=10)
        self.stats_text.insert('1.0', "Ready for simulation...")
        self.stats_text.config(state='disabled')
        
        # ------------------- Plot area -------------------
        plot_frame = ttk.Frame(main_frame)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(10, 6))
        self.fig.tight_layout(pad=3.0)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    # ---------- 新增：步长显示格式化 ----------
    def update_step_label(self, value):
        """当滑块拖动时，更新步长显示为一位小数"""
        self.step_label_text.set(f"{self.step_size.get():.1f}")
    
    # ---------- 原有方法保持不变 ----------
    def run_simulation(self):
        if self.is_playing:
            self.toggle_auto_play()
        N = self.num_steps.get()
        s = self.step_size.get()
        n_walkers = self.num_walkers.get()
        theta = np.random.uniform(0, 2*np.pi, (n_walkers, N))
        steps = s * np.exp(1j * theta)
        self.positions = np.cumsum(steps, axis=1)
        self.positions = np.concatenate([np.zeros((n_walkers, 1)), self.positions], axis=1)
        self.current_step.set(0)
        self.update_plots()
        self.update_statistics()

    def reset_simulation(self):
        if self.is_playing:
            self.toggle_auto_play()
        self.positions = None
        self.current_step.set(0)
        self.ax1.clear()
        self.ax2.clear()
        self.canvas.draw()
        self.stats_text.config(state='normal')
        self.stats_text.delete('1.0', tk.END)
        self.stats_text.insert('1.0', "Ready for simulation...")
        self.stats_text.config(state='disabled')
        
    def toggle_auto_play(self):
        if self.positions is None:
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.play_button.config(text="⏹ Stop")
            self.auto_play()
        else:
            self.play_button.config(text="▶▶ Play")
        
    def auto_play(self):
        if not self.is_playing or self.positions is None:
            return
        current = self.current_step.get()
        if current < self.positions.shape[1] - 1:
            self.animate_step(1)
            self.root.after(80, self.auto_play)
        else:
            self.is_playing = False
            self.play_button.config(text="▶▶ Play")
        
    def update_plots(self):
        self.ax1.clear()
        self.ax2.clear()
        if self.positions is None:
            self.canvas.draw()
            return
        idx = self.current_step.get()
        n_walkers = self.num_walkers.get()
        N = self.num_steps.get()
        s = self.step_size.get()
        
        for i in range(min(n_walkers, 20)):
            path = self.positions[i, :idx+1]
            self.ax1.plot(path.real, path.imag, 'b-', lw=1, alpha=0.3)
            if idx > 0:
                self.ax1.scatter(path[-1].real, path[-1].imag, color='red', s=20, alpha=0.6)
        self.ax1.scatter(0, 0, color='green', s=50, marker='o', label='Start', zorder=5)
        self.ax1.set_xlabel('x position')
        self.ax1.set_ylabel('y position')
        self.ax1.set_title(f'Random Walk (Step {idx}/{N})', fontsize=11)
        self.ax1.axis('equal')
        self.ax1.grid(True, alpha=0.3)
        self.ax1.legend(loc='upper right')
        
        if idx > 0:
            final_positions = self.positions[:, idx]
            displacements = np.abs(final_positions)
            self.ax2.hist(displacements, bins=30, density=True, alpha=0.7,
                         color='skyblue', edgecolor='black')
            sigma = s * np.sqrt(idx/2)
            r = np.linspace(0, max(displacements), 100)
            rayleigh_pdf = (r / sigma**2) * np.exp(-r**2 / (2*sigma**2))
            self.ax2.plot(r, rayleigh_pdf, 'r-', lw=2, label='Rayleigh fit')
            self.ax2.set_xlabel('Displacement R')
            self.ax2.set_ylabel('Probability density')
            self.ax2.set_title(f'Displacement Distribution (n={n_walkers})', fontsize=11)
            self.ax2.grid(True, alpha=0.3)
            self.ax2.legend()
        self.canvas.draw()
        
    def update_statistics(self):
        if self.positions is None:
            return
        idx = self.current_step.get()
        if idx == 0:
            return
        s = self.step_size.get()
        n_walkers = self.num_walkers.get()
        final_positions = self.positions[:, idx]
        displacements = np.abs(final_positions)
        R_mean = np.mean(displacements)
        R2_mean = np.mean(displacements**2)
        R2_theory = s**2 * idx
        error = abs(R2_mean - R2_theory) / R2_theory * 100 if R2_theory > 0 else 0
        
        stats = f"""
  SIMULATION STATISTICS
  {'='*38}
  Steps            : {idx}
  Step size        : {s:.2f}
  Walkers          : {n_walkers}
  {'-'*38}
  Mean <R>         : {R_mean:.2f}
  Mean <R2>        : {R2_mean:.2f}
  Theoretical <R2> : {R2_theory:.2f}
  Error            : {error:.2f}%
  {'='*38}
  Status: {'✓ VERIFIED' if error < 2 else '○ RUNNING...'}
  Error < 2% means simulation matches theory
        """
        self.stats_text.config(state='normal')
        self.stats_text.delete('1.0', tk.END)
        self.stats_text.insert('1.0', stats)
        self.stats_text.config(state='disabled')
        
    def animate_step(self, direction):
        if self.positions is None:
            return
        new_step = self.current_step.get() + direction
        max_step = self.positions.shape[1] - 1
        if 0 <= new_step <= max_step:
            self.current_step.set(new_step)
            self.update_plots()
            self.update_statistics()

    def export_data(self):
        if self.positions is None:
            print("No data to export. Run simulation first!")
            return
        filename = 'random_walk_data.csv'
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['walker', 'step', 'x', 'y'])
            for i in range(self.positions.shape[0]):
                for j in range(self.positions.shape[1]):
                    writer.writerow([i, j, 
                                   round(self.positions[i,j].real, 4), 
                                   round(self.positions[i,j].imag, 4)])
        stats_filename = 'statistics.txt'
        with open(stats_filename, 'w') as f:
            f.write("RANDOM WALK SIMULATION RESULTS\n")
            f.write("="*40 + "\n")
            f.write(f"Step size: {self.step_size.get():.2f}\n")
            f.write(f"Number of steps: {self.num_steps.get()}\n")
            f.write(f"Number of walkers: {self.num_walkers.get()}\n")
            f.write("="*40 + "\n")
            f.write(self.stats_text.get('1.0', tk.END))
        print(f"✅ Data exported to '{filename}'")
        print(f"✅ Statistics exported to '{stats_filename}'")


if __name__ == "__main__":
    root = tk.Tk()
    app = RandomWalkGUI(root)
    root.mainloop()