# Differentiable thin-lens / DOE forward model + joint optimization demo

A compact, fully-differentiable Fourier-optics imaging pipeline in PyTorch, and a
worked end-to-end optimization demo where the **optics** (a diffractive optical
element) and the **algorithm** (a reconstruction CNN) are trained together from a
single task loss.

## The physics (`optics_model.py`)

Incoherent imaging modelled from the pupil:

```
phi(x,y; depth) = phi_DOE(x,y)  +  phi_defocus(x,y; depth)
P(x,y)          = A(x,y) * exp(i * phi)            # complex pupil field, A = circular aperture
PSF             = |FFT{P}|^2      (unit-sum)       # incoherent point-spread function
sensor          = scene ⊛ PSF(depth) + noise       # image formation
```

- `phi_DOE` is the **learnable** phase mask, parameterised by Zernike coefficients
  (radial orders up to 6, piston/tip/tilt/pure-defocus excluded → 24 modes). Few,
  smooth, physically-meaningful parameters.
- `phi_defocus` is the depth-dependent wavefront error; object depth enters as a
  defocus coefficient `psi` (waves of defocus at the pupil edge).
- Everything uses `torch.fft`, so gradients flow from an image-domain loss all the
  way back to the DOE Zernike coefficients.

Key class: `DiffractiveOpticsModel(pupil_grid, psf_size, max_radial_order, learnable)`.
Set `learnable=False` for the ideal thin-lens baseline (flat phase).

## The task: extended depth of field (EDOF)

A fixed-focus lens is sharp at one depth and blurs elsewhere. The demo trains a
DOE whose PSF is nearly **depth-invariant**, paired with a CNN that inverts that
(depth-independent) blur — so the system stays sharp over a wide depth range.

Two systems are trained on identical data/compute:
- **Baseline**  — ideal thin lens (frozen flat phase) + trainable `ReconUNet`.
- **Joint**     — learnable DOE + trainable `ReconUNet`, one shared loss.

## Results (`fig_edof_results.png`, `fig_psf_gallery.png`)

Evaluated on held-out scenes across ±2 waves of defocus:

| metric (reconstruction PSNR)   | fixed lens | jointly-designed DOE |
|--------------------------------|-----------:|---------------------:|
| mean over depth                |  19.65 dB  |  **25.33 dB**        |
| worst depth (±2 waves)         |  14.61 dB  |  **20.10 dB**        |
| std across depth (flatness)    |   4.78     |  **2.01**            |

The joint system is deliberately *worse* at perfect focus (its raw PSF is not a
tight spot) but far better everywhere else — trading peak sharpness for depth
invariance, which the reconstruction network then exploits. This is the classic
wavefront-coding / end-to-end result (Dowski & Cathey 1995; Sitzmann et al. 2018),
reproduced here in a self-contained differentiable model.

## Files

- `optics_model.py`      — Zernike basis, `DiffractiveOpticsModel`, image formation, MTF.
- `recon_and_data.py`    — `ReconUNet` reconstructor + synthetic scene generator.
- `trained_edof.pt`      — trained DOE coefficients, both network weights, eval arrays, config.
- `fig_edof_results.png` — training curves, PSNR-vs-depth, learned DOE phase.
- `fig_psf_gallery.png`  — PSF stacks and example reconstructions across depth.

## Reuse / extend

```python
from optics_model import DiffractiveOpticsModel, sensor_image
m = DiffractiveOpticsModel(pupil_grid=128, psf_size=31, max_radial_order=6, learnable=True)
psf = m.psf(psi=1.2)            # PSF for an object at defocus 1.2 waves
img = sensor_image(scene, psf)  # differentiable sensor image
loss.backward()                 # gradients reach m.doe_coeffs
```

Natural next steps: RGB / chromatic PSFs, a physical height-map DOE parameterisation
with fabrication constraints (quantised phase levels), spatially-varying PSF for
field-dependent aberrations, or swapping the EDOF task for depth estimation /
hyperspectral / classification.
