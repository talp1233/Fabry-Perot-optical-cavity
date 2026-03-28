# Transfer Matrix Method — Fabry-Perot Optical Cavity Simulation

A Python simulation of optical thin-film structures using the Transfer Matrix Method (TMM), with applications to Fabry-Perot cavities and Distributed Bragg Reflectors (DBR).

**Author:** Tal · Technion EE  
**Context:** Portfolio project for Prof. Avi Zadok's photonics lab

---

## Overview

This project implements TMM from first principles to simulate light propagation through multilayer optical structures. Starting from Fresnel coefficients at a single interface, it builds up to full DBR-based microcavities with Q-factors exceeding 7,000.

### What it computes

- **Transmission & reflection spectra** for arbitrary multilayer stacks
- **Resonant wavelengths** with automatic peak detection
- **Free Spectral Range (FSR)**, **Finesse**, and **Q-factor**
- **FWHM** of resonance peaks (interpolated)
- **Intracavity field distribution** |E(z)|²
- **DBR stop-band** analysis

### Three simulation levels

| Level | Structure | Typical Q | Use case |
|-------|-----------|-----------|----------|
| Simple FP | ideal mirrors, tunable R | 2 – 800 | Understanding cavity physics |
| Asymmetric FP | R₁ ≠ R₂ | varies | Real-world imperfect mirrors |
| DBR-FP | (HL)ᴺ cavity (LH)ᴺ | 7,000+ | Realistic photonic microcavity |

## Physics Background

### Transfer Matrix Method

Every optical event — crossing an interface or propagating through a layer — is a 2×2 matrix acting on the field vector [E⁺, E⁻]:

**Interface matrix** (Fresnel reflection/transmission at boundary):

```
D_ij = (1/t_ij) × | 1      r_ij |
                   | r_ij   1    |
```

**Propagation matrix** (phase accumulation through a layer):

```
P = | e^(iδ)    0      |
    | 0       e^(-iδ)  |

where δ = 2π·n·d / λ
```

The total transfer matrix is the product of all individual matrices. Transmission and reflection are extracted from M₁₁ and M₂₁.

### DBR Mirrors

A Distributed Bragg Reflector alternates high-index (n_H) and low-index (n_L) quarter-wave layers. At the design wavelength, all partial reflections interfere constructively, achieving reflectivities above 99.9% with just 8-10 layer pairs.

## Results

### Effect of Mirror Reflectivity

![Comparison](comparison_R.png)

R = 4% (bare Fresnel) gives Finesse = 0.7. At R = 99%, Finesse = 312 with sub-nm linewidths.

### DBR-FP Microcavity

![DBR-FP](dbr_fp_cavity.png)

8-pair TiO₂/SiO₂ DBR mirrors around a half-wave SiO₂ cavity spacer:
- **Cavity mode:** λ = 600 nm
- **FWHM:** 0.08 nm
- **Q-factor:** 7,418
- **Total thickness:** 2.85 μm (33 layers)

### Field Enhancement

At R = 95%, the intracavity field intensity reaches **78× the incident field** — light bounces ~60 times before escaping.

## Usage

```python
from tmm_fabry_perot import *

# Simple FP with R = 90% mirrors
wavelengths = np.linspace(400e-9, 800e-9, 10000)
result = compute_spectrum(wavelengths, n_cavity=1.5, d=500e-9, R1=0.9, R2=0.9)
plt.plot(wavelengths * 1e9, result['T'])

# DBR-FP cavity
layers = build_dbr_fp_cavity(
    n_H=2.4, n_L=1.46, N_pairs=8,
    n_cavity=1.46, d_cavity=205e-9,
    lam_design=600e-9
)
result = compute_spectrum_multilayer(wavelengths, layers)

# General multilayer (any structure)
layers = [(2.4, 62.5e-9), (1.46, 102.7e-9), (2.4, 62.5e-9)]
M = multilayer_transfer_matrix(layers, wavelength=600e-9)
```

## Code Structure

```
tmm_fabry_perot.py
├── Core building blocks
│   ├── fresnel_coefficients()     — r, t at an interface
│   ├── interface_matrix()         — D_ij from Fresnel
│   ├── mirror_matrix()            — ideal mirror with tunable R
│   └── propagation_matrix()       — phase accumulation P
├── Cavity models
│   ├── total_transfer_matrix()    — simple FP (mirror-cavity-mirror)
│   ├── dbr_matrix()               — DBR mirror stack
│   ├── multilayer_transfer_matrix() — general N-layer structure
│   └── build_dbr_fp_cavity()      — assemble DBR-FP layer list
├── Analysis
│   ├── compute_spectrum()         — T(λ) and R(λ) sweep
│   ├── find_resonances()          — automatic peak detection
│   ├── compute_fwhm()             — interpolated linewidth
│   ├── compute_cavity_metrics()   — FSR, Finesse, Q analytical
│   └── compute_field_distribution() — |E(z)|² inside cavity
└── Visualization
    ├── plot_comparison()           — multi-R overlay
    └── plot_full_analysis()        — 2×2 panel (T, R, field on/off)
```

## Requirements

```
numpy
matplotlib
```

## References

- B.E.A. Saleh & M.C. Teich, *Fundamentals of Photonics*, Ch. 7 (Fabry-Perot) & Ch. 10 (Multilayer optics)
- H.A. Macleod, *Thin-Film Optical Filters*, 5th ed.
- P. Yeh, *Optical Waves in Layered Media*

## License

MIT
