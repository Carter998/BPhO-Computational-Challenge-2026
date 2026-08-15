import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from matplotlib.widgets import Button, TextBox

class BrownianMotionGUI:
    """
    Interactive Brownian motion simulation with GUI controls.
    """
    
    def __init__(self):
        # Simulation parameters
        self.params = {
            'N': 500,
            'box': 100.0,
            'm': 1.0,
            'M': 100.0,
            'r': 1.0,
            'R': 4.0,
            'speed': 3.0,
            'dt': 0.05,
            'frames': 2000
        }
        self.is_running = False
        self.anim = None
        self.reset()
        self._setup_figure()
        self._setup_controls()

        # Set window title (works for Tk, Qt, etc.)
        try:
            self.fig.canvas.manager.set_window_title('Brownian Motion Simulator')
        except AttributeError:
            try:
                self.fig.canvas.setWindowTitle('Brownian Motion Simulator')
            except AttributeError:
                pass

    def reset(self):
        """Reset simulation to initial state."""
        pad = self.params['r'] * 2
        self.x = np.random.uniform(pad, self.params['box']-pad, self.params['N'])
        self.y = np.random.uniform(pad, self.params['box']-pad, self.params['N'])
        ang = np.random.uniform(0, 2*np.pi, self.params['N'])
        self.vx = self.params['speed'] * np.cos(ang)
        self.vy = self.params['speed'] * np.sin(ang)

        self.X = self.params['box'] / 2
        self.Y = self.params['box'] / 2
        self.VX = 0.0
        self.VY = 0.0

        self.trail_x = [self.X]
        self.trail_y = [self.Y]
        self.trail_max = 500

        self.collisions = 0
        self.time = 0.0
        self.frame = 0

        if hasattr(self, 'fig'):
            self._update_display()

    def _setup_figure(self):
        """Create main figure and axes."""
        self.fig, (self.ax_main, self.ax_stats) = plt.subplots(
            1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [2.5, 1]}
        )
        self.fig.subplots_adjust(bottom=0.25)

        # Main simulation plot
        self.ax_main.set_xlim(0, self.params['box'])
        self.ax_main.set_ylim(0, self.params['box'])
        self.ax_main.set_aspect('equal')
        self.ax_main.set_xlabel('X (nm)')
        self.ax_main.set_ylabel('Y (nm)')
        self.ax_main.grid(True, alpha=0.2)
        self.ax_main.set_title('Brownian Motion', fontsize=13, fontweight='bold')

        # Small particles
        self.small_plot, = self.ax_main.plot([], [], 'bo', markersize=3, alpha=0.5)

        # Large particle (circle)
        self.large_circle = Circle(
            (self.X, self.Y), self.params['R'],
            color='red', fill=True, alpha=0.5,
            edgecolor='darkred', linewidth=2
        )
        self.ax_main.add_patch(self.large_circle)

        # Trajectory
        self.trail_plot, = self.ax_main.plot([], [], 'r-', lw=1.5, alpha=0.7)

        # Initial position marker
        self.init_marker, = self.ax_main.plot(
            self.X, self.Y, 'k+', markersize=12, markeredgewidth=2
        )

        self.ax_main.legend(
            [self.small_plot, self.trail_plot, self.large_circle, self.init_marker],
            ['Small particles', 'Trajectory', 'Large particle', 'Initial pos'],
            loc='upper right'
        )

        # Statistics panel (right)
        self.ax_stats.axis('off')
        self.ax_stats.set_xlim(0, 1)
        self.ax_stats.set_ylim(0, 1)
        self.ax_stats.text(0.5, 0.95, '📊 Statistics', fontsize=13,
                           ha='center', fontweight='bold')

        self.stats = {}
        y_pos = [0.82, 0.70, 0.58, 0.46, 0.34]
        labels = ['Time', 'Collisions', 'Large speed', 'Position', 'Collision rate']
        for label, y in zip(labels, y_pos):
            self.stats[label] = self.ax_stats.text(
                0.1, y, '', fontsize=11, transform=self.ax_stats.transAxes
            )

    def _setup_controls(self):
        """Create buttons and parameter input boxes."""
        # Buttons
        ax_run = plt.axes([0.08, 0.10, 0.10, 0.06])
        ax_stop = plt.axes([0.20, 0.10, 0.10, 0.06])
        ax_reset = plt.axes([0.32, 0.10, 0.10, 0.06])

        self.btn_run = Button(ax_run, '▶ Run', color='#90EE90', hovercolor='#32CD32')
        self.btn_stop = Button(ax_stop, '⏹ Stop', color='#FFB6C1', hovercolor='#FF6B6B')
        self.btn_reset = Button(ax_reset, '↺ Reset', color='#FFFACD', hovercolor='#FFD700')

        self.btn_run.on_clicked(self._on_run)
        self.btn_stop.on_clicked(self._on_stop)
        self.btn_reset.on_clicked(self._on_reset)

        # Parameter input boxes
        param_x = [0.55, 0.67, 0.79, 0.91]
        param_labels = [('M (10⁻³⁰kg)', 'M'), ('R (nm)', 'R'),
                        ('N', 'N'), ('Speed (nm/ps)', 'speed')]
        self.text_boxes = {}
        for (label, key), x in zip(param_labels, param_x):
            ax = plt.axes([x, 0.16, 0.08, 0.05])
            tb = TextBox(ax, label, initial=str(self.params[key]))
            tb.on_submit(lambda text, k=key: self._update_param(k, text))
            self.text_boxes[key] = tb

        self._update_display()

    def _update_param(self, key, value):
        """Update a parameter and reset if not running."""
        try:
            if key == 'N':
                self.params[key] = max(1, int(float(value)))
            else:
                self.params[key] = max(0.01, float(value))
            self.text_boxes[key].set_val(str(self.params[key]))
            if not self.is_running:
                self._on_stop(None)
                self.reset()
                self._update_display()
        except ValueError:
            self.text_boxes[key].set_val(str(self.params[key]))

    def _on_run(self, event):
        """Start simulation."""
        if not self.is_running:
            self.is_running = True
            self.btn_run.label.set_text('Running...')
            self.anim = FuncAnimation(
                self.fig, self._update_frame,
                frames=self.params['frames'],
                interval=20, blit=False,
                repeat=False
            )
            self.fig.canvas.draw_idle()

    def _on_stop(self, event):
        """Stop simulation."""
        self.is_running = False
        self.btn_run.label.set_text('▶ Run')
        if self.anim:
            self.anim.event_source.stop()
            self.anim = None

    def _on_reset(self, event):
        """Reset simulation."""
        self._on_stop(None)
        self.reset()
        self._update_display()

    def _wall_collisions(self):
        """Handle wall collisions for small and large particles."""
        r, R, box = self.params['r'], self.params['R'], self.params['box']
        # Small particles
        left = self.x < r
        right = self.x > box - r
        bottom = self.y < r
        top = self.y > box - r
        self.vx[left] *= -1
        self.vx[right] *= -1
        self.vy[bottom] *= -1
        self.vy[top] *= -1
        self.x = np.clip(self.x, r, box - r)
        self.y = np.clip(self.y, r, box - r)
        # Large particle
        if self.X < R or self.X > box - R:
            self.VX *= -1
            self.X = np.clip(self.X, R, box - R)
        if self.Y < R or self.Y > box - R:
            self.VY *= -1
            self.Y = np.clip(self.Y, R, box - R)

    def _particle_collisions(self):
        """Handle elastic collisions between small and large particles."""
        m, M = self.params['m'], self.params['M']
        r, R = self.params['r'], self.params['R']
        min_d = r + R
        for i in range(self.params['N']):
            dx = self.x[i] - self.X
            dy = self.y[i] - self.Y
            d2 = dx*dx + dy*dy
            if d2 < min_d*min_d and d2 > 1e-12:
                d = np.sqrt(d2)
                nx, ny = dx/d, dy/d
                v_rel = (self.vx[i] - self.VX)*nx + (self.vy[i] - self.VY)*ny
                if v_rel < 0:
                    total = m + M
                    impulse = 2 * m * M / total * v_rel
                    self.vx[i] -= impulse / m * nx
                    self.vy[i] -= impulse / m * ny
                    self.VX += impulse / M * nx
                    self.VY += impulse / M * ny
                    self.collisions += 1
                overlap = min_d - d
                if overlap > 0:
                    self.x[i] += nx * (overlap + 1e-6)
                    self.y[i] += ny * (overlap + 1e-6)

    def _thermalize(self):
        """Randomize velocities to maintain temperature."""
        N = self.params['N']
        speed = self.params['speed']
        n = max(1, int(N * 0.03))
        idx = np.random.choice(N, n, replace=False)
        ang = np.random.uniform(0, 2*np.pi, n)
        self.vx[idx] = speed * np.cos(ang)
        self.vy[idx] = speed * np.sin(ang)

    def _update_frame(self, frame):
        """Advance simulation by one frame."""
        dt = self.params['dt']
        self.frame = frame

        # Move particles
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.X += self.VX * dt
        self.Y += self.VY * dt

        self._wall_collisions()
        self._particle_collisions()
        self._thermalize()

        # Update trajectory
        self.trail_x.append(self.X)
        self.trail_y.append(self.Y)
        if len(self.trail_x) > self.trail_max:
            self.trail_x.pop(0)
            self.trail_y.pop(0)

        self.time = frame * dt
        self._update_display()
        return []

    def _update_display(self):
        """Refresh all plot elements and statistics."""
        # Update plots
        self.small_plot.set_data(self.x, self.y)
        self.large_circle.center = (self.X, self.Y)
        self.large_circle.radius = self.params['R']
        self.trail_plot.set_data(self.trail_x, self.trail_y)
        self.init_marker.set_data([self.X], [self.Y])

        # Update statistics
        speed = np.sqrt(self.VX**2 + self.VY**2)
        rate = self.collisions / self.time if self.time > 0 else 0

        self.stats['Time'].set_text(f'⏱ Time: {self.time:.2f} ps')
        self.stats['Collisions'].set_text(f'💥 Collisions: {self.collisions}')
        self.stats['Large speed'].set_text(f'🚀 Speed: {speed:.3f} nm/ps')
        self.stats['Position'].set_text(f'📍 ({self.X:.1f}, {self.Y:.1f}) nm')
        self.stats['Collision rate'].set_text(f'⚡ Rate: {rate:.2f} /ps')

        self.fig.canvas.draw_idle()

    def show(self):
        """Display the GUI."""
        plt.show()

if __name__ == '__main__':
    app = BrownianMotionGUI()
    app.show()