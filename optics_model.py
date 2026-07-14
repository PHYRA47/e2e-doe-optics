"""
Differentiable Fourier-optics forward model for end-to-end optics + algorithm design.

Physics
-------
We model an incoherent imaging system whose aperture carries a phase profile

    phi(x,y; depth) = phi_DOE(x,y) + phi_defocus(x,y; depth)

- phi_DOE is the *learnable* diffractive optical element (DOE), expressed as a
  weighted sum of Zernike polynomials over the pupil (few, physically meaningful
  parameters; smooth by construction).
- phi_defocus is the wavefront error a point source at a given (inverse) depth
  induces at the pupil.  In Zernike terms defocus is the W20 term; here we use the
  standard quadratic-in-pupil-radius form scaled by a "defocus coefficient" psi
  (units: waves of defocus at the aperture edge), which is what actually varies
  with object depth for a fixed-focus lens.

The complex pupil field is  P(x,y) = A(x,y) * exp(i*phi),  A = circular aperture.
The incoherent point-spread function is the squared magnitude of its Fraunhofer
(Fourier) transform:

    PSF = |F{P}|^2 ,   normalised to unit sum.

A sensor image is the scene convolved with the (depth-dependent) PSF plus noise.
Everything is written with torch.fft so gradients flow from image-domain loss all
the way back to the Zernike coefficients of the DOE.

This is the standard forward model used in end-to-end computational-imaging work
(e.g. wavefront coding / EDOF: Dowski & Cathey 1995; deep end-to-end DOE design:
Sitzmann et al. 2018).  It is deliberately compact so the whole joint-optimization
loop runs on CPU.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Zernike basis (Noll-ordered, over the unit disk)                            #
# --------------------------------------------------------------------------- #
def zernike_radial(n: int, m: int, rho: torch.Tensor) -> torch.Tensor:
    m = abs(m)
    R = torch.zeros_like(rho)
    for k in range((n - m) // 2 + 1):
        c = ((-1) ** k * math.factorial(n - k)) / (
            math.factorial(k)
            * math.factorial((n + m) // 2 - k)
            * math.factorial((n - m) // 2 - k)
        )
        R = R + c * rho ** (n - 2 * k)
    return R


def zernike_nm(n: int, m: int, rho: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Zernike polynomial Z_n^m over the unit disk (unnormalised, ~[-1,1] range)."""
    Rnm = zernike_radial(n, m, rho)
    if m > 0:
        Z = Rnm * torch.cos(m * theta)
    elif m < 0:
        Z = Rnm * torch.sin(-m * theta)
    else:
        Z = Rnm
    # mask outside unit disk
    return torch.where(rho <= 1.0, Z, torch.zeros_like(Z))


def build_zernike_basis(grid: int, max_radial_order: int, device="cpu", dtype=torch.float32):
    """
    Return (basis, names) where basis is [K, grid, grid] of Zernike modes and
    names is the list of (n, m).  Piston, tip, tilt and pure defocus are excluded
    (piston/tip/tilt are irrelevant to the PSF shape; defocus is supplied by depth).
    """
    xs = torch.linspace(-1, 1, grid, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    rho = torch.sqrt(xx ** 2 + yy ** 2)
    theta = torch.atan2(yy, xx)
    modes, names = [], []
    for n in range(0, max_radial_order + 1):
        for m in range(-n, n + 1, 2):
            if (n, m) in [(0, 0), (1, -1), (1, 1), (2, 0)]:
                continue  # skip piston, tilt, and pure defocus
            modes.append(zernike_nm(n, m, rho, theta))
            names.append((n, m))
    basis = torch.stack(modes, 0) if modes else torch.zeros(0, grid, grid)
    return basis, names


# --------------------------------------------------------------------------- #
# Optical system                                                              #
# --------------------------------------------------------------------------- #
class DiffractiveOpticsModel(torch.nn.Module):
    """
    Differentiable pupil-to-PSF model with a learnable DOE (Zernike coefficients).

    Parameters
    ----------
    pupil_grid : int
        Pupil (and FFT) grid size.
    psf_size : int
        Cropped PSF support returned to the imaging pipeline.
    max_radial_order : int
        Highest Zernike radial order used for the DOE.
    learnable : bool
        If False the DOE coefficients are frozen at zero (ideal thin lens baseline).
    """

    def __init__(self, pupil_grid=128, psf_size=31, max_radial_order=6,
                 learnable=True, device="cpu"):
        super().__init__()
        self.pupil_grid = pupil_grid
        self.psf_size = psf_size
        self.device = device

        xs = torch.linspace(-1, 1, pupil_grid)
        yy, xx = torch.meshgrid(xs, xs, indexing="ij")
        rho = torch.sqrt(xx ** 2 + yy ** 2)
        aperture = (rho <= 1.0).float()
        self.register_buffer("aperture", aperture)
        self.register_buffer("rho2", (rho ** 2) * aperture)  # for defocus phase

        basis, names = build_zernike_basis(pupil_grid, max_radial_order, device=device)
        basis = basis * aperture.unsqueeze(0)
        self.register_buffer("zernike_basis", basis)      # [K, G, G]
        self.zernike_names = names
        self.num_modes = basis.shape[0]

        coeffs = torch.zeros(self.num_modes)
        if learnable:
            self.doe_coeffs = torch.nn.Parameter(coeffs)  # in radians of wavefront
        else:
            self.register_buffer("doe_coeffs", coeffs)
        self.learnable = learnable

    # -- phase pieces ------------------------------------------------------- #
    def doe_phase(self) -> torch.Tensor:
        """Learnable DOE wavefront phase [G, G] (radians)."""
        return torch.tensordot(self.doe_coeffs, self.zernike_basis, dims=([0], [0]))

    def defocus_phase(self, psi: float) -> torch.Tensor:
        """Depth-induced defocus wavefront: psi waves over the pupil -> radians."""
        # 2*pi*psi * rho^2  gives psi waves of defocus at the pupil edge (rho=1)
        return 2 * math.pi * psi * self.rho2

    # -- PSF ---------------------------------------------------------------- #
    def psf(self, psi: float) -> torch.Tensor:
        """Incoherent, unit-sum PSF for a source with defocus coefficient psi."""
        phase = self.doe_phase() + self.defocus_phase(psi)
        pupil = self.aperture * torch.exp(1j * phase.to(torch.complex64))
        field = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(pupil)))
        psf = (field.real ** 2 + field.imag ** 2)
        # crop central psf_size x psf_size
        c = self.pupil_grid // 2
        h = self.psf_size // 2
        psf = psf[c - h:c + h + 1, c - h:c + h + 1]
        psf = psf / (psf.sum() + 1e-12)
        return psf

    def psf_stack(self, psis) -> torch.Tensor:
        """Stack of PSFs over a list/tensor of defocus coefficients -> [D, k, k]."""
        return torch.stack([self.psf(float(p)) for p in psis], 0)


# --------------------------------------------------------------------------- #
# Image formation                                                             #
# --------------------------------------------------------------------------- #
def convolve(image: torch.Tensor, psf: torch.Tensor) -> torch.Tensor:
    """
    Convolve a batch of images [B, 1, H, W] with a single PSF [k, k]
    (same PSF applied to the whole batch).  'same' spatial size, reflect pad.
    """
    k = psf.shape[-1]
    pad = k // 2
    weight = psf.flip(-1, -2).unsqueeze(0).unsqueeze(0)  # correlation->convolution
    x = F.pad(image, (pad, pad, pad, pad), mode="reflect")
    return F.conv2d(x, weight)


def sensor_image(image, psf, read_noise=0.01, seed=None):
    """Blur an image by a PSF and add Gaussian read noise."""
    blurred = convolve(image, psf)
    if read_noise and read_noise > 0:
        g = torch.Generator(device=blurred.device)
        if seed is not None:
            g.manual_seed(seed)
        blurred = blurred + read_noise * torch.randn(blurred.shape, generator=g,
                                                      device=blurred.device)
    return blurred.clamp(0, 1)


def mtf_from_psf(psf: torch.Tensor) -> torch.Tensor:
    """Radial-friendly 2-D MTF (normalised modulation transfer function)."""
    otf = torch.fft.fftshift(torch.fft.fft2(psf))
    mtf = otf.abs()
    return mtf / (mtf.max() + 1e-12)
