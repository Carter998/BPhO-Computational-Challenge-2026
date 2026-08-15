import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.special import genlaguerre, lpmv, factorial
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# Physical Functions: Hydrogen-like Wavefunctions
# ==============================================================================

def sph_harm_real(l, m, theta, phi):
    """
    Computes the real-valued spherical harmonics Y_{lm}(theta, phi).
    This is used to define the angular shape of the orbital.
    
    Args:
        l (int): Azimuthal quantum number.
        m (int): Magnetic quantum number.
        theta (np.ndarray): Polar angle.
        phi (np.ndarray): Azimuthal angle.
    
    Returns:
        np.ndarray: Real spherical harmonic values.
    """
    # Normalization factor
    if m == 0:
        norm = np.sqrt((2 * l + 1) / (4 * np.pi))
    else:
        norm = np.sqrt((2 * l + 1) / (2 * np.pi) * factorial(l - abs(m)) / factorial(l + abs(m)))
    
    # Associated Legendre polynomial P_l^{|m|}(cos(theta))
    x = np.cos(theta)
    P_lm = lpmv(abs(m), l, x)
    
    # Real combinations of complex spherical harmonics
    if m == 0:
        return norm * P_lm
    elif m > 0:
        return (-1)**abs(m) * norm * P_lm * np.cos(m * phi)
    else:  # m < 0
        return (-1)**abs(m) * norm * P_lm * np.sin(abs(m) * phi)


def radial_wavefunction(n, l, Z, r):
    """
    Computes the hydrogenic radial wavefunction R_{nl}(r) for a given nuclear charge Z.
    
    Args:
        n (int): Principal quantum number.
        l (int): Azimuthal quantum number.
        Z (float): Nuclear charge.
        r (np.ndarray): Radial distance (in units of Bohr radius a_0).
    
    Returns:
        np.ndarray: Radial wavefunction values.
    """
    a0 = 1.0  # Bohr radius in atomic units
    rho = 2 * Z * r / (n * a0)
    
    # Avoid division by zero at r=0
    rho = np.where(rho < 1e-12, 1e-12, rho)
    
    # Normalization factor (scales with Z^(3/2))
    norm = np.sqrt((2 * Z / (n * a0))**3 * factorial(n - l - 1) / (2 * n * factorial(n + l)))
    
    # Generalized Laguerre polynomial L_{n-l-1}^{2l+1}(rho)
    lag = genlaguerre(n - l - 1, 2 * l + 1)(rho)
    
    R = norm * np.exp(-rho / 2) * (rho**l) * lag
    return R


def wavefunction(n, l, m, Z, r, theta, phi):
    """
    Computes the full hydrogenic wavefunction psi_{nlm}(r, theta, phi).
    psi = R_{nl}(r) * Y_{lm}(theta, phi)
    
    Returns:
        np.ndarray: Wavefunction values.
    """
    R = radial_wavefunction(n, l, Z, r)
    Y = sph_harm_real(l, m, theta, phi)
    return R * Y


def get_orbital_energy(n, Z):
    """
    Computes the energy of the hydrogenic orbital.
    E_n = -13.6 * Z^2 / n^2 (eV)
    """
    return -13.6 * (Z**2) / (n**2)


# ==============================================================================
# Setup the Interactive Visualizer
# ==============================================================================

# Create the figure and axes. Use a large canvas for better visualization.
fig = plt.figure(figsize=(16, 7))
fig.canvas.manager.set_window_title('Hydrogenic Orbitals Visualizer')  # Avoid "Figure 1"

# 2D Slice Plot
ax_2d = fig.add_subplot(1, 2, 1)
ax_2d.set_xlabel('x (a₀)')
ax_2d.set_ylabel('z (a₀)')
ax_2d.set_title('2D Slice of Probability Density |ψ|² (y=0)')
ax_2d.set_aspect('equal')

# 3D Scatter Plot
ax_3d = fig.add_subplot(1, 2, 2, projection='3d')
ax_3d.set_xlabel('x (a₀)')
ax_3d.set_ylabel('y (a₀)')
ax_3d.set_zlabel('z (a₀)')
ax_3d.set_title('3D Wavefunction Lobes (Color = Sign of ψ)')

plt.subplots_adjust(bottom=0.25, wspace=0.3)

# ==============================================================================
# Create Control Sliders
# ==============================================================================

# Adjust slider positions to fit the bottom of the figure
ax_n = plt.axes([0.10, 0.12, 0.18, 0.03])
ax_l = plt.axes([0.35, 0.12, 0.18, 0.03])
ax_m = plt.axes([0.60, 0.12, 0.18, 0.03])
ax_Z = plt.axes([0.85, 0.12, 0.10, 0.03])

# Instantiate sliders
slider_n = Slider(ax_n, 'Principal (n)', 1, 5, valinit=2, valstep=1)
slider_l = Slider(ax_l, 'Azimuthal (l)', 0, 4, valinit=1, valstep=1)
slider_m = Slider(ax_m, 'Magnetic (m)', -4, 4, valinit=0, valstep=1)
slider_Z = Slider(ax_Z, 'Charge (Z)', 1, 6, valinit=1, valstep=1)

# ==============================================================================
# Info Text Display
# ==============================================================================

ax_info = plt.axes([0.05, 0.02, 0.90, 0.07])
ax_info.axis('off')
info_text = ax_info.text(0.5, 0.5, '', ha='center', va='center', fontsize=11, transform=ax_info.transAxes)

# ==============================================================================
# Plotting Functions
# ==============================================================================

def plot_2d_slice(n, l, m, Z):
    """
    Generates a 2D heatmap of the probability density |ψ|² in the xz-plane (y=0).
    """
    ax_2d.clear()
    
    # Adaptive grid range to visualize the orbital properly
    size = n * 5 / Z + 2
    x = np.linspace(-size, size, 300)
    z = np.linspace(-size, size, 300)
    X, Z_grid = np.meshgrid(x, z)
    
    # Convert Cartesian (x, 0, z) to Spherical
    R_grid = np.sqrt(X**2 + Z_grid**2 + 1e-12)
    Theta = np.arccos(Z_grid / R_grid)
    Phi = np.where(X >= 0, 0.0, np.pi)  # y=0 implies phi=0 for x>0, phi=pi for x<0
    
    # Compute probability density |ψ|²
    psi = wavefunction(n, l, m, Z, R_grid, Theta, Phi)
    prob = np.abs(psi)**2
    
    # Plot heatmap (using inferno for high contrast probability density)
    im = ax_2d.pcolormesh(X, Z_grid, prob, shading='auto', cmap='inferno')
    
    # Add contour lines for better structural visibility
    if np.max(prob) > 0:
        max_val = np.max(prob)
        levels = np.linspace(0.05 * max_val, max_val, 10)
        ax_2d.contour(X, Z_grid, prob, levels=levels, colors='white', alpha=0.3, linewidths=0.5)
    
    # Labels and limits
    ax_2d.set_xlabel('x (a₀)')
    ax_2d.set_ylabel('z (a₀)')
    ax_2d.set_title(f'2D Slice (y=0) | n={n}, l={l}, m={m}, Z={Z}')
    ax_2d.set_aspect('equal')
    ax_2d.set_xlim(-size, size)
    ax_2d.set_ylim(-size, size)


def plot_3d_scatter(n, l, m, Z):
    """
    Generates a 3D scatter plot of the wavefunction ψ.
    Uses a diverging colormap to distinguish positive (red) and negative (blue) lobes,
    providing a clear visual representation of the orbital geometry.
    """
    ax_3d.clear()
    
    # Adaptive grid range
    size = n * 4 / Z + 2
    grid_points = 45  # Sufficient for a good density, not too heavy
    x = np.linspace(-size, size, grid_points)
    y = np.linspace(-size, size, grid_points)
    z = np.linspace(-size, size, grid_points)
    X, Y, Z_grid = np.meshgrid(x, y, z)
    
    # Convert Cartesian to Spherical
    R_grid = np.sqrt(X**2 + Y**2 + Z_grid**2 + 1e-12)
    Theta = np.arccos(Z_grid / R_grid)
    Phi = np.arctan2(Y, X)
    
    # Compute wavefunction
    psi = wavefunction(n, l, m, Z, R_grid, Theta, Phi)
    
    # Threshold: only plot regions where |ψ| is significant
    max_val = np.max(np.abs(psi))
    threshold = 0.10 * max_val if max_val > 0 else 0
    mask = np.abs(psi) > threshold
    
    if np.any(mask):
        indices = np.where(mask)
        # Limit number of points for performance (dense grid can be heavy)
        if len(indices[0]) > 6000:
            sample = np.random.choice(len(indices[0]), 6000, replace=False)
            indices = tuple(idx[sample] for idx in indices)
        
        x_pts = X[indices]
        y_pts = Y[indices]
        z_pts = Z_grid[indices]
        c_pts = psi[indices]  # Color by the value of ψ, not just |ψ|²
        
        # Diverging colormap (RdBu_r) shows positive (red) and negative (blue) lobes
        ax_3d.scatter(x_pts, y_pts, z_pts,
                      c=c_pts, cmap='RdBu_r',
                      alpha=0.8, s=12, edgecolors='none')
    
    # Labels and limits
    ax_3d.set_xlabel('x (a₀)')
    ax_3d.set_ylabel('y (a₀)')
    ax_3d.set_zlabel('z (a₀)')
    ax_3d.set_title(f'3D Orbital ψ | n={n}, l={l}, m={m}, Z={Z}')
    ax_3d.set_xlim(-size, size)
    ax_3d.set_ylim(-size, size)
    ax_3d.set_zlim(-size, size)
    ax_3d.set_box_aspect([1, 1, 1])


# ==============================================================================
# Update Callback Function
# ==============================================================================

def update(val):
    # Get current slider values
    n = int(slider_n.val)
    l = int(slider_l.val)
    m = int(slider_m.val)
    Z = int(slider_Z.val)
    
    # Enforce quantum mechanical constraints
    if l >= n:
        l = n - 1
        slider_l.set_val(l)
    
    if abs(m) > l:
        m = l if m > 0 else -l
        slider_m.set_val(m)
    
    # Generate orbital naming
    l_names = ['s', 'p', 'd', 'f', 'g']
    if l == 0:
        orb_name = f"{n}s"
    elif l == 1:
        m_labels = {0: 'z', 1: 'x', -1: 'y'}
        orb_name = f"{n}p_{m_labels.get(m, '?')}"
    elif l == 2:
        m_labels = {0: 'z²', 1: 'xz', -1: 'yz', 2: 'xy', -2: 'x²-y²'}
        orb_name = f"{n}d_{m_labels.get(m, '?')}"
    else:
        m_label = f"m={m}"
        orb_name = f"{n}{l_names[l]}_{m_label}"
    
    # Compute physical properties
    energy = get_orbital_energy(n, Z)
    radial_nodes = n - l - 1
    angular_nodes = l
    
    # Update info text
    info_str = (
        f"Orbital: {orb_name} | "
        f"n={n}, l={l}, m={m}, Z={Z} | "
        f"Energy: {energy:.2f} eV | "
        f"Nodes: Radial={radial_nodes}, Angular={angular_nodes} | "
        f"Total Nodes={n-1}"
    )
    info_text.set_text(info_str)
    
    # Regenerate plots
    plot_2d_slice(n, l, m, Z)
    plot_3d_scatter(n, l, m, Z)
    
    # Redraw figure
    fig.canvas.draw_idle()


# ==============================================================================
# Register Slider Events and Initialize
# ==============================================================================

slider_n.on_changed(update)
slider_l.on_changed(update)
slider_m.on_changed(update)
slider_Z.on_changed(update)

# Initial plot generation
update(0)

# Show the interactive window
plt.show()