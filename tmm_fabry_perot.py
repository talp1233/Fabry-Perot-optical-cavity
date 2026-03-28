"""
Transfer Matrix Method (TMM) Simulation of a Fabry-Perot Optical Cavity
========================================================================
Author: Tal
Project: Portfolio project for Prof. Avi Zadok's lab (Technion EE)

Computes:
  - Transmission & reflection spectra with configurable mirror reflectivity
  - Resonant frequencies and wavelengths
  - Free Spectral Range (FSR), Finesse, Q-factor
  - Intracavity field distribution
  - Comparison: low-R vs high-R mirrors

Theory:
  Each layer is represented by two 2x2 matrices:
    - Interface matrix D_ij: handles reflection/transmission at boundary
    - Propagation matrix P_j: handles phase accumulation through layer
  
  For mirrors with arbitrary reflectivity R (e.g. dielectric coatings):
    - Mirror matrix models the mirror as a lossless element
      with field coefficients r = sqrt(R), t = sqrt(1-R)
  
  Total transfer matrix: M = M_mirror1 * P_cavity * M_mirror2
  Transmission: t = 1/M[0,0], T = |t|^2
"""

import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# Core TMM Building Blocks
# =============================================================================

def fresnel_coefficients(n_i: float, n_j: float) -> tuple[float, float]:
    """
    Fresnel reflection and transmission coefficients at normal incidence.
    These are FIELD (amplitude) coefficients, not power.
    """
    r_ij = (n_i - n_j) / (n_i + n_j)
    t_ij = 2 * n_i / (n_i + n_j)
    return r_ij, t_ij


def interface_matrix(n_i: float, n_j: float) -> np.ndarray:
    """
    Interface matrix D_ij from Fresnel coefficients.
    For a simple dielectric boundary (no coating).
    """
    r, t = fresnel_coefficients(n_i, n_j)
    return (1 / t) * np.array([[1, r], [r, 1]], dtype=complex)


def mirror_matrix(R: float) -> np.ndarray:
    """
    Transfer matrix for a mirror with power reflectivity R.
    
    Models a lossless mirror (e.g. dielectric coating) as:
      r = sqrt(R)   (field reflection coefficient)
      t = sqrt(1-R)  (field transmission coefficient)
    
    Same structure as an interface matrix, but R is a free parameter
    instead of being fixed by Fresnel equations.
    
    Parameters
    ----------
    R : power reflectivity (0 to 1). R=0 -> no mirror, R=1 -> perfect mirror.
    """
    r = np.sqrt(R)
    t = np.sqrt(1 - R)
    return (1 / t) * np.array([[1, r], [r, 1]], dtype=complex)


def propagation_matrix(n: float, d: float, wavelength: float) -> np.ndarray:
    """
    Propagation matrix P for a layer of thickness d and refractive index n.
    
    P = [[e^(i*delta),  0          ],
         [0,            e^(-i*delta)]]
    
    where delta = 2*pi*n*d / lambda
    """
    delta = 2 * np.pi * n * d / wavelength
    return np.array([
        [np.exp(1j * delta), 0],
        [0, np.exp(-1j * delta)]
    ], dtype=complex)


def total_transfer_matrix(n_cavity: float, d: float, wavelength: float,
                          R1: float, R2: float) -> np.ndarray:
    """
    Total transfer matrix for a Fabry-Perot cavity with ideal mirrors.
    
    Structure: [Mirror 1] --- cavity (n, d) --- [Mirror 2]
    M = M_mirror1 * P_cavity * M_mirror2
    """
    M1 = mirror_matrix(R1)
    P = propagation_matrix(n_cavity, d, wavelength)
    M2 = mirror_matrix(R2)
    return M1 @ P @ M2


# =============================================================================
# DBR (Distributed Bragg Reflector) & General Multilayer
# =============================================================================

def dbr_matrix(n_H: float, n_L: float, N_pairs: int,
               lam_design: float, wavelength: float,
               n_in: float = None, n_out: float = None) -> np.ndarray:
    """
    Transfer matrix for a DBR mirror stack.
    
    Structure: n_in | (H L)^N | n_out
    
    Each H layer has thickness d_H = lam_design / (4 * n_H)
    Each L layer has thickness d_L = lam_design / (4 * n_L)
    
    At the design wavelength, each layer is exactly quarter-wave,
    and all reflections add constructively → maximum reflectivity.
    
    Parameters
    ----------
    n_H        : high refractive index material (e.g. TiO2 = 2.4)
    n_L        : low refractive index material (e.g. SiO2 = 1.46)
    N_pairs    : number of H/L pairs (more pairs = higher R)
    lam_design : design wavelength [meters] (center of stop band)
    wavelength : actual wavelength for computation [meters]
    n_in       : refractive index before the DBR (default: 1.0, air)
    n_out      : refractive index after the DBR (default: n_L)
    """
    if n_in is None:
        n_in = 1.0
    if n_out is None:
        n_out = n_L
    
    d_H = lam_design / (4 * n_H)
    d_L = lam_design / (4 * n_L)
    
    # Start with identity matrix
    M = np.eye(2, dtype=complex)
    
    # Entry interface: n_in -> first H layer
    M = M @ interface_matrix(n_in, n_H)
    
    for _ in range(N_pairs):
        # Propagate through H layer
        M = M @ propagation_matrix(n_H, d_H, wavelength)
        # Interface H -> L
        M = M @ interface_matrix(n_H, n_L)
        # Propagate through L layer
        M = M @ propagation_matrix(n_L, d_L, wavelength)
        # Interface L -> H (for next pair) or L -> n_out (last pair)
        if _ < N_pairs - 1:
            M = M @ interface_matrix(n_L, n_H)
    
    # Exit interface: last L layer -> n_out
    M = M @ interface_matrix(n_L, n_out)
    
    return M


def dbr_reflectivity(n_H: float, n_L: float, N_pairs: int,
                     n_in: float = 1.0) -> float:
    """
    Analytical reflectivity of a DBR at the design wavelength.
    
    R = ((n_in * n_L^(2N) - n_H^(2N)) / (n_in * n_L^(2N) + n_H^(2N)))^2
    
    This is exact at the Bragg wavelength.
    """
    ratio = (n_H / n_L) ** (2 * N_pairs)
    r = (n_in - ratio) / (n_in + ratio)  # simplified for n_out=n_L substrate
    return r ** 2


def multilayer_transfer_matrix(layers: list[tuple[float, float]],
                               wavelength: float,
                               n_in: float = 1.0,
                               n_out: float = 1.0) -> np.ndarray:
    """
    General TMM for an arbitrary multilayer stack.
    
    This is the most general function — handles any sequence of layers.
    
    Parameters
    ----------
    layers     : list of (n, d) tuples for each layer. n = refractive index,
                 d = thickness [meters]. Ordered left to right.
    wavelength : free-space wavelength [meters]
    n_in       : refractive index of input medium
    n_out      : refractive index of output medium
    
    Returns
    -------
    M : 2x2 total transfer matrix
    """
    if len(layers) == 0:
        return interface_matrix(n_in, n_out)
    
    # Entry: n_in -> first layer
    M = interface_matrix(n_in, layers[0][0])
    
    for i, (n, d) in enumerate(layers):
        # Propagate through this layer
        M = M @ propagation_matrix(n, d, wavelength)
        
        # Interface to next layer or to output
        n_next = layers[i + 1][0] if i < len(layers) - 1 else n_out
        M = M @ interface_matrix(n, n_next)
    
    return M


def build_dbr_fp_cavity(n_H: float, n_L: float, N_pairs: int,
                        n_cavity: float, d_cavity: float,
                        lam_design: float) -> list[tuple[float, float]]:
    """
    Build the layer list for a full DBR-FP cavity:
    
    [DBR mirror 1] --- cavity --- [DBR mirror 2]
    (H L)^N  ---  cavity  ---  (H L)^N
    
    Returns a list of (n, d) tuples ready for multilayer_transfer_matrix().
    """
    d_H = lam_design / (4 * n_H)
    d_L = lam_design / (4 * n_L)
    
    layers = []
    
    # DBR Mirror 1: N pairs of (H, L)
    for _ in range(N_pairs):
        layers.append((n_H, d_H))
        layers.append((n_L, d_L))
    
    # Cavity spacer
    layers.append((n_cavity, d_cavity))
    
    # DBR Mirror 2: N pairs of (L, H) — reversed for symmetry
    for _ in range(N_pairs):
        layers.append((n_L, d_L))
        layers.append((n_H, d_H))
    
    return layers


def compute_spectrum_multilayer(wavelengths: np.ndarray,
                                layers: list[tuple[float, float]],
                                n_in: float = 1.0,
                                n_out: float = 1.0) -> dict:
    """
    Compute T and R spectra for a general multilayer stack.
    """
    N = len(wavelengths)
    T = np.zeros(N)
    R_arr = np.zeros(N)
    
    for i, lam in enumerate(wavelengths):
        M = multilayer_transfer_matrix(layers, lam, n_in, n_out)
        t = 1.0 / M[0, 0]
        r = M[1, 0] / M[0, 0]
        T[i] = np.abs(t) ** 2
        R_arr[i] = np.abs(r) ** 2
    
    return {'T': T, 'R': R_arr}


# =============================================================================
# Spectrum Computation (simple cavity)
# =============================================================================

def compute_spectrum(wavelengths: np.ndarray, n_cavity: float, d: float,
                     R1: float, R2: float) -> dict:
    """
    Compute transmission and reflection spectra using TMM.
    Returns dict with: T, R (power), t, r (field, complex)
    """
    N = len(wavelengths)
    T = np.zeros(N)
    R_arr = np.zeros(N)
    t_field = np.zeros(N, dtype=complex)
    r_field = np.zeros(N, dtype=complex)
    
    for i, lam in enumerate(wavelengths):
        M = total_transfer_matrix(n_cavity, d, lam, R1, R2)
        t = 1.0 / M[0, 0]
        r = M[1, 0] / M[0, 0]
        t_field[i] = t
        r_field[i] = r
        T[i] = np.abs(t) ** 2
        R_arr[i] = np.abs(r) ** 2
    
    return {'T': T, 'R': R_arr, 't': t_field, 'r': r_field}


# =============================================================================
# Resonance Analysis
# =============================================================================

def find_resonances(wavelengths: np.ndarray, T: np.ndarray,
                    threshold: float = None) -> dict:
    """
    Find resonance peaks in the transmission spectrum.
    If threshold is None, uses 30% of the max T value (adaptive).
    """
    if threshold is None:
        threshold = 0.3 * np.max(T)
    peak_indices = []
    for i in range(1, len(T) - 1):
        if T[i] > T[i-1] and T[i] > T[i+1] and T[i] > threshold:
            peak_indices.append(i)
    
    peak_indices = np.array(peak_indices, dtype=int)
    peak_wavelengths = wavelengths[peak_indices] if len(peak_indices) > 0 else np.array([])
    
    FSR = np.abs(np.diff(peak_wavelengths)) if len(peak_wavelengths) >= 2 else np.array([])
    
    return {'wavelengths': peak_wavelengths, 'indices': peak_indices, 'FSR': FSR}


def compute_fwhm(wavelengths: np.ndarray, T: np.ndarray,
                 peak_idx: int) -> float:
    """
    Compute Full Width at Half Maximum of a peak.
    Walks left/right from peak, interpolates for sub-pixel accuracy.
    """
    T_peak = T[peak_idx]
    T_half = T_peak / 2
    
    # Search left
    left_idx = peak_idx
    while left_idx > 0 and T[left_idx] > T_half:
        left_idx -= 1
    if left_idx < peak_idx and T[left_idx + 1] != T[left_idx]:
        frac = (T_half - T[left_idx]) / (T[left_idx + 1] - T[left_idx])
        lam_left = wavelengths[left_idx] + frac * (wavelengths[left_idx + 1] - wavelengths[left_idx])
    else:
        lam_left = wavelengths[left_idx]
    
    # Search right
    right_idx = peak_idx
    while right_idx < len(T) - 1 and T[right_idx] > T_half:
        right_idx += 1
    if right_idx > peak_idx and T[right_idx] != T[right_idx - 1]:
        frac = (T_half - T[right_idx]) / (T[right_idx - 1] - T[right_idx])
        lam_right = wavelengths[right_idx] - frac * (wavelengths[right_idx] - wavelengths[right_idx - 1])
    else:
        lam_right = wavelengths[right_idx]
    
    return lam_right - lam_left


def compute_cavity_metrics(n_cavity: float, d: float, R1: float,
                           R2: float, lam_ref: float = 600e-9) -> dict:
    """
    Compute analytical Fabry-Perot cavity metrics.
    For asymmetric mirrors, uses R_eff = sqrt(R1*R2).
    """
    c = 3e8
    R_eff = np.sqrt(R1 * R2)
    
    FSR_freq = c / (2 * n_cavity * d)
    FSR_wavelength = lam_ref ** 2 / (2 * n_cavity * d)
    Finesse = np.pi * np.sqrt(R_eff) / (1 - R_eff)
    m = 2 * n_cavity * d / lam_ref
    Q = m * Finesse
    T_peak = ((1 - R1) * (1 - R2)) / (1 - R_eff) ** 2
    
    return {
        'FSR_freq': FSR_freq, 'FSR_wavelength': FSR_wavelength,
        'Finesse': Finesse, 'Q_factor': Q, 'mode_number': m,
        'T_peak': T_peak, 'R_eff': R_eff
    }


# =============================================================================
# Field Distribution
# =============================================================================

def compute_field_distribution(n_cavity: float, d: float,
                               wavelength: float, R1: float, R2: float,
                               num_points: int = 500) -> dict:
    """
    Compute |E(z)|^2 inside the cavity.
    At each z:  E(z) = E+ * e^(ikz) + E- * e^(-ikz)
    """
    k = 2 * np.pi * n_cavity / wavelength
    
    M = total_transfer_matrix(n_cavity, d, wavelength, R1, R2)
    t_total = 1.0 / M[0, 0]
    
    # At exit (z=d), before mirror 2
    M2 = mirror_matrix(R2)
    field_at_exit = M2 @ np.array([t_total, 0], dtype=complex)
    E_plus_at_d = field_at_exit[0]
    E_minus_at_d = field_at_exit[1]
    
    z = np.linspace(0, d, num_points)
    E_plus = E_plus_at_d * np.exp(1j * k * (z - d))
    E_minus = E_minus_at_d * np.exp(-1j * k * (z - d))
    
    E_total = E_plus + E_minus
    intensity = np.abs(E_total) ** 2
    
    return {'z': z, 'intensity': intensity, 'E_field': E_total}


# =============================================================================
# Plotting
# =============================================================================

def plot_comparison(wavelengths_nm, wavelengths, n_cavity, d,
                    R_values, save_path=None):
    """
    Plot transmission spectra for multiple R values side by side.
    """
    fig, axes = plt.subplots(len(R_values), 1, figsize=(11, 3.2 * len(R_values)),
                              sharex=True)
    if len(R_values) == 1:
        axes = [axes]
    
    colors = ['#3266ad', '#1D9E75', '#D85A30', '#7F77DD']
    
    for idx, R in enumerate(R_values):
        ax = axes[idx]
        result = compute_spectrum(wavelengths, n_cavity, d, R, R)
        T = result['T']
        metrics = compute_cavity_metrics(n_cavity, d, R, R)
        resonances = find_resonances(wavelengths, T, threshold=None)
        
        color = colors[idx % len(colors)]
        ax.plot(wavelengths_nm, T, color=color, linewidth=1.5)
        ax.fill_between(wavelengths_nm, T, alpha=0.07, color=color)
        
        if len(resonances['indices']) > 0:
            ax.plot(wavelengths_nm[resonances['indices']],
                    T[resonances['indices']], 'v', color='#D85A30',
                    markersize=6, zorder=5)
        
        fwhm_str = ''
        if len(resonances['indices']) > 0:
            mid = len(resonances['indices']) // 2
            fwhm = compute_fwhm(wavelengths, T, resonances['indices'][mid])
            fwhm_str = f'\nFWHM = {fwhm*1e9:.2f} nm'
        
        textstr = (f"R = {R*100:.0f}%    Finesse = {metrics['Finesse']:.1f}"
                   f"    Q = {metrics['Q_factor']:.0f}{fwhm_str}")
        ax.text(0.97, 0.88, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.6))
        
        ax.set_ylabel('T')
        ax.set_ylim(-0.02, 1.12)
        ax.grid(True, alpha=0.2)
    
    axes[-1].set_xlabel('Wavelength (nm)')
    fig.suptitle('Effect of Mirror Reflectivity on Fabry-Perot Response\n'
                 f'n = {n_cavity}, d = {d*1e9:.0f} nm',
                 fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def plot_full_analysis(wavelengths_nm, wavelengths, n_cavity, d, R1, R2,
                       save_path=None):
    """
    Complete 2x2 analysis: T spectrum, R spectrum, field on/off resonance.
    """
    result = compute_spectrum(wavelengths, n_cavity, d, R1, R2)
    T, R = result['T'], result['R']
    resonances = find_resonances(wavelengths, T, threshold=None)
    metrics = compute_cavity_metrics(n_cavity, d, R1, R2)
    energy_err = np.max(np.abs(T + R - 1))
    
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f'Fabry-Perot TMM Analysis — R$_1$={R1*100:.0f}%, R$_2$={R2*100:.0f}%, '
                 f'n={n_cavity}, d={d*1e9:.0f} nm',
                 fontsize=13, fontweight='bold')
    
    # (0,0) Transmission
    ax = axes[0, 0]
    ax.plot(wavelengths_nm, T, color='#3266ad', linewidth=1.5)
    ax.fill_between(wavelengths_nm, T, alpha=0.06, color='#3266ad')
    if len(resonances['indices']) > 0:
        ax.plot(wavelengths_nm[resonances['indices']],
                T[resonances['indices']], 'v', color='#D85A30', markersize=7)
    ax.set_ylabel('Transmittance T')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylim(-0.02, 1.12)
    ax.grid(True, alpha=0.2)
    ax.set_title('Transmission spectrum')
    textstr = (f"Finesse = {metrics['Finesse']:.1f}\n"
               f"FSR = {metrics['FSR_wavelength']*1e9:.1f} nm\n"
               f"Q = {metrics['Q_factor']:.0f}\n"
               f"|T+R-1| = {energy_err:.1e}")
    ax.text(0.97, 0.95, textstr, transform=ax.transAxes, fontsize=9,
            va='top', ha='right',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.5))
    
    # (0,1) Reflection
    ax = axes[0, 1]
    ax.plot(wavelengths_nm, R, color='#993C1D', linewidth=1.2)
    ax.fill_between(wavelengths_nm, R, alpha=0.06, color='#993C1D')
    ax.set_ylabel('Reflectance R')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylim(-0.02, 1.12)
    ax.grid(True, alpha=0.2)
    ax.set_title('Reflection spectrum')
    
    # (1,0) Field at resonance
    ax = axes[1, 0]
    if len(resonances['wavelengths']) > 0:
        lam_res = resonances['wavelengths'][len(resonances['wavelengths']) // 2]
        field_res = compute_field_distribution(n_cavity, d, lam_res, R1, R2)
        z_nm = field_res['z'] * 1e9
        ax.plot(z_nm, field_res['intensity'], color='#1D9E75', linewidth=1.5)
        ax.fill_between(z_nm, field_res['intensity'], alpha=0.1, color='#1D9E75')
        ax.axvline(x=0, color='gray', lw=2, alpha=0.4)
        ax.axvline(x=d * 1e9, color='gray', lw=2, alpha=0.4)
        ax.set_title(f'Field at resonance — λ = {lam_res*1e9:.1f} nm')
        peak_enh = np.max(field_res['intensity'])
        ax.text(0.97, 0.92, f'Peak |E|² = {peak_enh:.1f}×',
                transform=ax.transAxes, fontsize=10, va='top', ha='right',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#d4edda', alpha=0.7))
    ax.set_ylabel('|E(z)|²')
    ax.set_xlabel('Position z (nm)')
    ax.grid(True, alpha=0.2)
    
    # (1,1) Field off-resonance
    ax = axes[1, 1]
    if len(resonances['wavelengths']) >= 2:
        idx = len(resonances['wavelengths']) // 2
        lam_off = (resonances['wavelengths'][idx] + resonances['wavelengths'][idx - 1]) / 2
    elif len(resonances['wavelengths']) == 1:
        lam_off = resonances['wavelengths'][0] * 1.05
    else:
        lam_off = 550e-9
    field_off = compute_field_distribution(n_cavity, d, lam_off, R1, R2)
    z_nm = field_off['z'] * 1e9
    ax.plot(z_nm, field_off['intensity'], color='#993C1D', linewidth=1.5)
    ax.fill_between(z_nm, field_off['intensity'], alpha=0.1, color='#993C1D')
    ax.axvline(x=0, color='gray', lw=2, alpha=0.4)
    ax.axvline(x=d * 1e9, color='gray', lw=2, alpha=0.4)
    ax.set_title(f'Field off-resonance — λ = {lam_off*1e9:.1f} nm')
    ax.set_ylabel('|E(z)|²')
    ax.set_xlabel('Position z (nm)')
    ax.grid(True, alpha=0.2)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


# =============================================================================
# Main
# =============================================================================

def main():
    n_cavity = 1.5
    d = 500e-9
    
    # High resolution for sharp peaks
    wavelengths_nm = np.linspace(300, 1200, 20000)
    wavelengths = wavelengths_nm * 1e-9
    
    # =========================================================================
    # 1. COMPARISON: R = 4%, 50%, 90%, 99%
    # =========================================================================
    print("=" * 60)
    print("COMPARISON: Low R vs High R mirrors")
    print("=" * 60)
    
    R_values = [0.04, 0.50, 0.90, 0.99]
    for R in R_values:
        m = compute_cavity_metrics(n_cavity, d, R, R)
        print(f"  R = {R*100:5.1f}%  |  Finesse = {m['Finesse']:8.1f}"
              f"  |  Q = {m['Q_factor']:10.0f}"
              f"  |  FSR = {m['FSR_wavelength']*1e9:.1f} nm")
    
    plot_comparison(wavelengths_nm, wavelengths, n_cavity, d, R_values,
                    save_path='comparison_R.png')
    
    # =========================================================================
    # 2. FULL ANALYSIS: R = 95% symmetric
    # =========================================================================
    print("\n" + "=" * 60)
    print("FULL ANALYSIS: R = 95% symmetric mirrors")
    print("=" * 60)
    
    R1, R2 = 0.95, 0.95
    result = compute_spectrum(wavelengths, n_cavity, d, R1, R2)
    T, R = result['T'], result['R']
    
    energy_err = np.max(np.abs(T + R - 1))
    print(f"Energy conservation: max|T+R-1| = {energy_err:.2e}")
    
    resonances = find_resonances(wavelengths, T, threshold=None)
    metrics = compute_cavity_metrics(n_cavity, d, R1, R2)
    
    print(f"\nResonances found: {len(resonances['wavelengths'])}")
    for i, lam in enumerate(resonances['wavelengths']):
        fwhm = compute_fwhm(wavelengths, T, resonances['indices'][i])
        print(f"  m={len(resonances['wavelengths'])-i+1}:  "
              f"lambda = {lam*1e9:.2f} nm   FWHM = {fwhm*1e9:.3f} nm")
    
    print(f"\nFinesse  = {metrics['Finesse']:.1f}")
    print(f"Q-factor = {metrics['Q_factor']:.0f}")
    print(f"T_peak   = {metrics['T_peak']*100:.1f}%")
    
    plot_full_analysis(wavelengths_nm, wavelengths, n_cavity, d, R1, R2,
                       save_path='analysis_R95.png')
    
    # =========================================================================
    # 3. ASYMMETRIC: R1=99%, R2=80%
    # =========================================================================
    print("\n" + "=" * 60)
    print("ASYMMETRIC: R1 = 99%, R2 = 80%")
    print("=" * 60)
    
    R1a, R2a = 0.99, 0.80
    ma = compute_cavity_metrics(n_cavity, d, R1a, R2a)
    print(f"T_peak  = {ma['T_peak']*100:.1f}% (< 100% because R1 != R2)")
    print(f"Finesse = {ma['Finesse']:.1f}")
    
    plot_full_analysis(wavelengths_nm, wavelengths, n_cavity, d, R1a, R2a,
                       save_path='analysis_asymmetric.png')
    
    # =========================================================================
    # 4. DBR MIRROR: Reflectivity vs number of pairs
    # =========================================================================
    print("\n" + "=" * 60)
    print("DBR MIRROR: TiO2/SiO2, design λ = 600 nm")
    print("=" * 60)
    
    n_H = 2.4    # TiO2
    n_L = 1.46   # SiO2
    lam_design = 600e-9
    
    # Reflectivity vs N pairs (analytical)
    print(f"\n  n_H = {n_H} (TiO2),  n_L = {n_L} (SiO2)")
    print(f"  Design wavelength = {lam_design*1e9:.0f} nm\n")
    for N in [1, 2, 3, 5, 8, 10, 15, 20]:
        R_dbr = dbr_reflectivity(n_H, n_L, N)
        print(f"  N = {N:2d} pairs  →  R = {R_dbr*100:.4f}%")
    
    # DBR spectrum for different N
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('DBR Mirror Reflectivity — TiO₂/SiO₂ stack\n'
                 f'n_H={n_H}, n_L={n_L}, λ_design={lam_design*1e9:.0f} nm',
                 fontsize=13, fontweight='bold')
    
    N_values = [2, 5, 10, 20]
    colors_dbr = ['#3266ad', '#1D9E75', '#D85A30', '#7F77DD']
    
    for idx, N_p in enumerate(N_values):
        ax = axes[idx // 2, idx % 2]
        
        T_arr = np.zeros(len(wavelengths))
        R_arr = np.zeros(len(wavelengths))
        for i, lam in enumerate(wavelengths):
            M = dbr_matrix(n_H, n_L, N_p, lam_design, lam)
            t = 1.0 / M[0, 0]
            r = M[1, 0] / M[0, 0]
            T_arr[i] = np.abs(t) ** 2
            R_arr[i] = np.abs(r) ** 2
        
        color = colors_dbr[idx]
        ax.plot(wavelengths_nm, R_arr, color=color, linewidth=1.5)
        ax.fill_between(wavelengths_nm, R_arr, alpha=0.08, color=color)
        
        R_peak = dbr_reflectivity(n_H, n_L, N_p)
        ax.set_title(f'N = {N_p} pairs → R = {R_peak*100:.2f}%')
        ax.set_ylabel('Reflectance R')
        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylim(-0.02, 1.05)
        ax.axvline(x=lam_design*1e9, color='gray', lw=0.8, ls='--', alpha=0.5)
        ax.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig('dbr_reflectivity.png', dpi=150, bbox_inches='tight')
    print("\nSaved: dbr_reflectivity.png")
    plt.show()
    
    # =========================================================================
    # 5. DBR-FP CAVITY: Real photonic structure
    # =========================================================================
    print("\n" + "=" * 60)
    print("DBR-FP CAVITY: Full photonic cavity simulation")
    print("=" * 60)
    
    N_dbr = 8  # 8 pairs per mirror
    n_cav = 1.46  # SiO2 cavity (same as L layer)
    d_cav = lam_design / (2 * n_cav)  # half-wave cavity spacer
    
    R_dbr_analytical = dbr_reflectivity(n_H, n_L, N_dbr)
    print(f"\n  DBR mirrors: {N_dbr} pairs, R = {R_dbr_analytical*100:.4f}%")
    print(f"  Cavity: n={n_cav}, d={d_cav*1e9:.1f} nm (half-wave spacer)")
    
    # Build the full layer structure
    layers = build_dbr_fp_cavity(n_H, n_L, N_dbr, n_cav, d_cav, lam_design)
    print(f"  Total layers: {len(layers)}")
    print(f"  Total thickness: {sum(d for _, d in layers)*1e9:.1f} nm")
    
    # Compute spectrum
    result_dbr = compute_spectrum_multilayer(wavelengths, layers)
    T_dbr = result_dbr['T']
    R_dbr = result_dbr['R']
    
    energy_err = np.max(np.abs(T_dbr + R_dbr - 1))
    print(f"  Energy conservation: max|T+R-1| = {energy_err:.2e}")
    
    # Find the cavity resonance (narrow peak in the stop band)
    resonances_dbr = find_resonances(wavelengths, T_dbr)
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), 
                                     height_ratios=[3, 1], sharex=True)
    fig.suptitle(f'DBR Fabry-Perot Cavity — {N_dbr} pairs TiO₂/SiO₂\n'
                 f'Cavity: n={n_cav}, d={d_cav*1e9:.1f} nm',
                 fontsize=13, fontweight='bold')
    
    ax1.plot(wavelengths_nm, T_dbr, color='#3266ad', linewidth=1.2)
    ax1.fill_between(wavelengths_nm, T_dbr, alpha=0.06, color='#3266ad')
    if len(resonances_dbr['indices']) > 0:
        ax1.plot(wavelengths_nm[resonances_dbr['indices']],
                T_dbr[resonances_dbr['indices']], 'v', color='#D85A30',
                markersize=8, label='Cavity resonance')
    ax1.set_ylabel('Transmittance T')
    ax1.set_ylim(-0.02, 1.12)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.2)
    ax1.axvline(x=lam_design*1e9, color='gray', lw=0.8, ls='--', alpha=0.4,
                label='Design λ')
    
    # Annotate cavity mode
    if len(resonances_dbr['wavelengths']) > 0:
        # Find the resonance closest to design wavelength
        dists = np.abs(resonances_dbr['wavelengths'] - lam_design)
        best = np.argmin(dists)
        lam_cav = resonances_dbr['wavelengths'][best]
        T_cav = T_dbr[resonances_dbr['indices'][best]]
        fwhm_cav = compute_fwhm(wavelengths, T_dbr, resonances_dbr['indices'][best])
        Q_cav = lam_cav / fwhm_cav if fwhm_cav > 0 else float('inf')
        
        textstr = (f"Cavity mode: λ = {lam_cav*1e9:.2f} nm\n"
                   f"FWHM = {fwhm_cav*1e9:.4f} nm\n"
                   f"Q = {Q_cav:.0f}\n"
                   f"DBR R = {R_dbr_analytical*100:.2f}%")
        ax1.text(0.03, 0.95, textstr, transform=ax1.transAxes, fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.6))
        
        print(f"\n  Cavity resonance: λ = {lam_cav*1e9:.2f} nm")
        print(f"  FWHM = {fwhm_cav*1e9:.4f} nm")
        print(f"  Q-factor = {Q_cav:.0f}")
    
    ax2.plot(wavelengths_nm, R_dbr, color='#993C1D', linewidth=1)
    ax2.fill_between(wavelengths_nm, R_dbr, alpha=0.06, color='#993C1D')
    ax2.set_ylabel('Reflectance R')
    ax2.set_xlabel('Wavelength (nm)')
    ax2.set_ylim(-0.02, 1.05)
    ax2.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig('dbr_fp_cavity.png', dpi=150, bbox_inches='tight')
    print("Saved: dbr_fp_cavity.png")
    plt.show()


if __name__ == '__main__':
    main()
