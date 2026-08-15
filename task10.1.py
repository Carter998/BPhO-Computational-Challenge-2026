import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.special import genlaguerre, lpmv, factorial
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# PHYSICAL CORE: HYDROGENIC WAVEFUNCTIONS
# ==============================================================================

def sph_harm_real(l, m, theta, phi):
    """
    Computes the real-valued spherical harmonics Y_{lm}(theta, phi).
    This shapes the angular distribution of the orbital.
    """
    if m == 0:
        norm = np.sqrt((2 * l + 1) / (4 * np.pi))
    else:
        norm = np.sqrt((2 * l + 1) / (2 * np.pi) * factorial(l - abs(m)) / factorial(l + abs(m)))
    
    x = np.cos(theta)
    P_lm = lpmv(abs(m), l, x)
    
    if m == 0:
        return norm * P_lm
    elif m > 0:
        return (-1)**abs(m) * norm * P_lm * np.cos(m * phi)
    else:
        return (-1)**abs(m) * norm * P_lm * np.sin(abs(m) * phi)


def radial_wavefunction(n, l, Z, r):
    """
    Computes the radial part R_{nl}(r) for a hydrogenic atom with nuclear charge Z.
    r is in units of the Bohr radius a_0.
    """
    a0 = 1.0
    rho = 2 * Z * r / (n * a0)
    rho = np.where(rho < 1e-12, 1e-12, rho)  # avoid singularity at r=0
    
    norm = np.sqrt((2 * Z / (n * a0))**3 * factorial(n - l - 1) / (2 * n * factorial(n + l)))
    lag = genlaguerre(n - l - 1, 2 * l + 1)(rho)
    
    return norm * np.exp(-rho / 2) * (rho**l) * lag


def wavefunction(n, l, m, Z, r, theta, phi):
    """Full hydrogenic wavefunction psi_{nlm}(r, theta, phi)."""
    return radial_wavefunction(n, l, Z, r) * sph_harm_real(l, m, theta, phi)


# ==============================================================================
# PLOTTING FUNCTIONS
# ==============================================================================

def compute_2d_slice(n, l, m, Z, grid_res=250, size_factor=5.0):
    """Computes the probability density |ψ|² in the xz-plane (y=0)."""
    size = n * size_factor / Z + 2
    x = np.linspace(-size, size, grid_res)
    z = np.linspace(-size, size, grid_res)
    X, Zg = np.meshgrid(x, z)
    
    R = np.sqrt(X**2 + Zg**2 + 1e-12)
    Theta = np.arccos(Zg / R)
    Phi = np.where(X >= 0, 0.0, np.pi)  # y=0 implies phi=0 or pi
    
    psi = wavefunction(n, l, m, Z, R, Theta, Phi)
    prob = np.abs(psi)**2
    return X, Zg, prob, size


def plot_2d_slice(ax, n, l, m, Z):
    """Plots a 2D heatmap of the probability density."""
    ax.clear()
    X, Zg, prob, size = compute_2d_slice(n, l, m, Z)
    
    im = ax.pcolormesh(X, Zg, prob, shading='auto', cmap='inferno')
    if np.max(prob) > 0:
        levels = np.linspace(0.05 * np.max(prob), np.max(prob), 8)
        ax.contour(X, Zg, prob, levels=levels, colors='white', alpha=0.3, linewidths=0.5)
    
    ax.set_xlabel('x (a₀)')
    ax.set_ylabel('z (a₀)')
    ax.set_title(f'2D Slice (y=0) | n={n}, l={l}, m={m}, Z={Z}')
    ax.set_aspect('equal')
    ax.set_xlim(-size, size)
    ax.set_ylim(-size, size)
    return im


def compute_3d_scatter(n, l, m, Z, grid_res=40, size_factor=4.0):
    """Generates point cloud data for the 3D wavefunction."""
    size = n * size_factor / Z + 2
    x = np.linspace(-size, size, grid_res)
    y = np.linspace(-size, size, grid_res)
    z = np.linspace(-size, size, grid_res)
    X, Y, Zg = np.meshgrid(x, y, z)
    
    R = np.sqrt(X**2 + Y**2 + Zg**2 + 1e-12)
    Theta = np.arccos(Zg / R)
    Phi = np.arctan2(Y, X)
    
    psi = wavefunction(n, l, m, Z, R, Theta, Phi)
    threshold = 0.10 * np.max(np.abs(psi)) if np.max(np.abs(psi)) > 0 else 0
    mask = np.abs(psi) > threshold
    
    if not np.any(mask):
        return np.array([]), np.array([]), np.array([]), np.array([]), size
    
    idx = np.where(mask)
    if len(idx[0]) > 6000:
        sample = np.random.choice(len(idx[0]), 6000, replace=False)
        idx = tuple(i[sample] for i in idx)
    
    return X[idx], Y[idx], Zg[idx], psi[idx], size


def plot_3d_scatter(ax, n, l, m, Z):
    """Plots a 3D scatter visualization of the wavefunction lobes."""
    ax.clear()
    x_pts, y_pts, z_pts, c_pts, size = compute_3d_scatter(n, l, m, Z)
    
    if len(x_pts) > 0:
        # Diverging colormap (RdBu_r) shows positive (red) and negative (blue) lobes
        ax.scatter(x_pts, y_pts, z_pts, c=c_pts, cmap='RdBu_r', alpha=0.7, s=8)
    
    ax.set_xlabel('x (a₀)')
    ax.set_ylabel('y (a₀)')
    ax.set_zlabel('z (a₀)')
    ax.set_title(f'3D Orbital ψ | n={n}, l={l}, m={m}, Z={Z}')
    ax.set_xlim(-size, size)
    ax.set_ylim(-size, size)
    ax.set_zlim(-size, size)
    ax.set_box_aspect([1, 1, 1])


def plot_sp_hybrid(ax, mixing_coef, n=2, Z=1):
    """
    Visualizes an sp hybrid orbital by linearly combining 2s and 2p_z.
    This is a foundational example of how linear combinations of hydrogenic
    orbitals approximate multi-electron / multi-atom molecular bonding.
    """
    ax.clear()
    size = n * 4 / Z + 2
    x = np.linspace(-size, size, 200)
    z = np.linspace(-size, size, 200)
    X, Zg = np.meshgrid(x, z)
    
    R = np.sqrt(X**2 + Zg**2 + 1e-12)
    Theta = np.arccos(Zg / R)
    Phi = np.where(X >= 0, 0.0, np.pi)
    
    # Get 2s and 2p_z orbitals
    psi_s = wavefunction(n, 0, 0, Z, R, Theta, Phi)   # 2s
    psi_p = wavefunction(n, 1, 0, Z, R, Theta, Phi)   # 2p_z
    
    # Linear combination: Ψ = Ψ_2s + λ * Ψ_2p_z
    psi_hybrid = psi_s + mixing_coef * psi_p
    prob = np.abs(psi_hybrid)**2
    
    im = ax.pcolormesh(X, Zg, prob, shading='auto', cmap='viridis')
    ax.set_xlabel('x (a₀)')
    ax.set_ylabel('z (a₀)')
    ax.set_title(f'Linear Combination: 2s + λ·2p_z (λ={mixing_coef:.2f})')
    ax.set_aspect('equal')
    ax.set_xlim(-size, size)
    ax.set_ylim(-size, size)
    
    # Add explanation text inside the plot
    text = "How multi-electron/multi-atom bonding starts:\n"
    text += "Adding s and p orbitals creates 'sp' hybrids,\n"
    text += "which direct electron density toward bonding partners."
    ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=9,
            va='top', ha='left', color='white', weight='bold',
            bbox=dict(facecolor='black', alpha=0.5, edgecolor='none'))
    return im


# ==============================================================================
# INTERACTIVE APPLICATION SETUP
# ==============================================================================

# Build figure with a custom window title (not "Figure 1")
fig = plt.figure(figsize=(15, 10))
fig.canvas.manager.set_window_title('Easy Hydrogenic Orbital Visualizer')

# Layout: Top two plots side by side, bottom plot full width
ax_2d = fig.add_subplot(2, 2, 1)
ax_3d = fig.add_subplot(2, 2, 2, projection='3d')
ax_hybrid = fig.add_subplot(2, 1, 2)

plt.subplots_adjust(bottom=0.25, hspace=0.35, wspace=0.25)

# ==============================================================================
# INTERFACE WIDGETS
# ==============================================================================

# Sliders for quantum numbers
ax_n = plt.axes([0.10, 0.10, 0.15, 0.03])
ax_l = plt.axes([0.30, 0.10, 0.15, 0.03])
ax_m = plt.axes([0.50, 0.10, 0.15, 0.03])
ax_Z = plt.axes([0.70, 0.10, 0.10, 0.03])

slider_n = Slider(ax_n, 'n', 1, 5, valinit=2, valstep=1)
slider_l = Slider(ax_l, 'l', 0, 4, valinit=1, valstep=1)
slider_m = Slider(ax_m, 'm', -4, 4, valinit=0, valstep=1)
slider_Z = Slider(ax_Z, 'Z', 1, 6, valinit=1, valstep=1)

# Slider for mixing coefficient (hybridization)
ax_lambda = plt.axes([0.30, 0.05, 0.30, 0.03])
slider_lambda = Slider(ax_lambda, 'Hybrid λ (mix 2s + λ·2p_z)', 0.0, 2.0, valinit=0.5)

# Button to animate m-morphing
ax_btn = plt.axes([0.70, 0.05, 0.15, 0.03])
btn_morph = Button(ax_btn, 'Morph m (-l → +l)')

# ==============================================================================
# UPDATE LOGIC
# ==============================================================================

def update(val=None):
    """Callback for all sliders to refresh the plots."""
    n = int(slider_n.val)
    l = int(slider_l.val)
    m = int(slider_m.val)
    Z = int(slider_Z.val)
    
    # Enforce valid quantum numbers
    if l >= n:
        l = n - 1
        slider_l.set_val(l)
    if abs(m) > l:
        m = l if m > 0 else -l
        slider_m.set_val(m)
    
    # Plot single orbital
    plot_2d_slice(ax_2d, n, l, m, Z)
    plot_3d_scatter(ax_3d, n, l, m, Z)
    
    # Plot hybrid orbital (using n=2 as default for demonstration)
    lambda_coef = slider_lambda.val
    plot_sp_hybrid(ax_hybrid, lambda_coef, n=2, Z=Z)
    
    fig.canvas.draw_idle()

# ==============================================================================
# M-MORPHING ANIMATION LOGIC
# ==============================================================================

morph_running = False
timer = None

def start_morph(event):
    """Starts/stops the m-morphing animation which cycles m from -l to +l."""
    global morph_running, timer
    if morph_running:
        morph_running = False
        if timer is not None:
            timer.stop()
        btn_morph.label.set_text('Morph m (-l → +l)')
    else:
        morph_running = True
        btn_morph.label.set_text('Stop Morph')
        morph_step()

def morph_step():
    """Timer callback that steps m forward, triggering the UI update."""
    global timer, morph_running
    if not morph_running:
        return
    
    l = int(slider_l.val)
    if l > 0:
        current_m = int(slider_m.val)
        next_m = current_m + 1
        if next_m > l:
            next_m = -l
        slider_m.set_val(next_m)
        update(None)  # force redraw
    
    # Schedule next step with a 400ms delay
    timer = fig.canvas.new_timer(interval=400)
    timer.add_callback(morph_step)
    timer.start()

btn_morph.on_clicked(start_morph)

# ==============================================================================
# REGISTER CALLBACKS AND INITIALIZE
# ==============================================================================

slider_n.on_changed(update)
slider_l.on_changed(update)
slider_m.on_changed(update)
slider_Z.on_changed(update)
slider_lambda.on_changed(update)

# Initial render
update(None)

plt.show()