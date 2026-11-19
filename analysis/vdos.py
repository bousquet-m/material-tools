#!/usr/bin/env python3
"""
vdos.py -- vibrational density of states from a trajectory (position
autocorrelation via FFT, x freq^2). Importable-function interface.

    from vdos import run, autocorrelation_fft, gauss_smooth, vdos_figure
    ds = run({"run": "traj.xyz"}, dt=40, sigma=10)
    # ds[label] -> (freq_cm1, {"total": vdos, species: vdos})

Packaged from vdos-in2o3.py: autocorrelation_fft and gauss_smooth kept as-is.

Assumptions / hardcoded defaults (all are arguments):
  - dt is the timestep in ATOMIC UNITS (1 a.u. = 0.02418885 fs); freq in cm^-1.
  - VDOS = position ACF x freq^2 (= velocity spectrum); normalized af(0)=1, so
    partials are rescaled by norm_species/norm_total.
  - sigma is the Gaussian smoothing width in cm^-1.
"""
import warnings

import numpy as np
from ase.io import iread

from gofr import collect_files, detect_species

AU2S = 0.02418885e-15
C_CM = 299792458.0 * 100.0


def autocorrelation_fft(data, dt):
    """Position autocorrelation via FFT. data: (nframes,nat,3); dt in a.u.
    Returns time(fs), af_time, freq(cm^-1), af_freq, norm."""
    nframes, nat, _ = data.shape
    N = 2 * nframes
    time = np.linspace(0, N * dt * AU2S, N, endpoint=False) * 1e15
    freq = np.fft.fftfreq(N, dt * AU2S) / C_CM
    af_freq = np.zeros(N, dtype="c16")
    for iat in range(nat):
        for d in range(3):
            f = np.zeros(N, dtype="c16")
            f[0:N // 2] = data[:, iat, d]
            f[N // 2:N] = data[::-1, iat, d]
            af_freq += np.abs(np.fft.fft(f)) ** 2
    af_freq *= freq ** 2
    af_time = np.fft.ifft(af_freq)
    norm = af_time[0].real
    af_time /= af_time[0].real
    af_freq = np.fft.fft(af_time)
    return time[0:N // 2], af_time[0:N // 2], freq, af_freq, norm


def gauss_smooth(freq, af_freq, sigma=50):
    """Gaussian smoothing in the frequency domain."""
    delta_freq = freq[1] - freq[0]
    domain_kernel = max(int(6 * sigma / delta_freq), 10)
    x = np.linspace(-domain_kernel * delta_freq, domain_kernel * delta_freq,
                    2 * domain_kernel + 1, endpoint=True)
    kernel = np.exp(-x ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return np.convolve(af_freq, kernel, mode="same")


def read_positions(path):
    """Return (positions (nframes,nat,3) Å, symbols (nat,))."""
    frames = list(iread(str(path), index=":"))
    if not frames:
        raise RuntimeError(f"no frames in {path}")
    sym = np.array(frames[0].get_chemical_symbols())
    return np.stack([f.get_positions() for f in frames], axis=0), sym


def compute_vdos(path, species=None, dt=40.0, sigma=10.0, pattern="*.xyz"):
    """Total + per-species smoothed VDOS for one dataset. Returns (freq, {name: vdos}).

    VDOS needs one continuous trajectory, so only the first matched file is used;
    extra matches are warned about rather than silently dropped.
    """
    files = collect_files(path, pattern)
    if len(files) > 1:
        warnings.warn(
            f"{path}: {len(files)} files matched; VDOS needs a single continuous "
            f"trajectory -- using only {files[0].name} and ignoring "
            f"{len(files) - 1} other(s).", stacklevel=2)
    pos, sym = read_positions(files[0])
    if species is None:
        species = sorted(set(sym))
    _, _, freq, af_total, norm_total = autocorrelation_fft(pos, dt)
    smooth = {"total": gauss_smooth(freq, af_total, sigma).real}
    for s in species:
        mask = sym == s
        if not np.any(mask):
            continue
        _, _, _, af_s, norm_s = autocorrelation_fft(pos[:, mask, :], dt)
        smooth[s] = gauss_smooth(freq, af_s * (norm_s / norm_total), sigma).real
    return freq, smooth


def run(inputs, species=None, dt=40.0, sigma=10.0, pattern="*.xyz"):
    """VDOS for a dict {label: path}. Returns {label: (freq, {name: vdos})}."""
    all_files = [f for path in inputs.values() for f in collect_files(path, pattern)]
    if species is None:
        species = detect_species(all_files)
    return {label: compute_vdos(path, species, dt, sigma, pattern)
            for label, path in inputs.items()}


def vdos_figure(datasets, species=None, fmax=5000.0):
    """Overlay total + per-species VDOS up to fmax. Returns a matplotlib Figure."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10.colors
    for di, (label, (freq, smooth)) in enumerate(datasets.items()):
        dom = (freq >= 0) & (freq < fmax)
        cols = ["total"] + [k for k in smooth if k != "total"]
        for ci, c in enumerate(cols):
            ax.plot(freq[dom], smooth[c][dom], color=colors[di % 10],
                    ls=["-", "--", ":", "-."][ci % 4], label=f"{label} {c}")
    ax.set_xlabel(r"$\omega$ (cm$^{-1}$)")
    ax.set_ylabel("VDOS (arb. u.)")
    ax.set_title("Vibrational density of states")
    ax.legend()
    fig.tight_layout()
    return fig


def write_dat(path, label, freq, smooth, fmax=5000.0):
    dom = (freq >= 0) & (freq < fmax)
    cols = ["total"] + [k for k in smooth if k != "total"]
    with open(path, "w") as f:
        f.write(f"# VDOS  dataset={label}  (freq in cm^-1)\n")
        f.write("# " + f"{'freq':>12}" + "".join(f"{'vdos_'+c:>16}" for c in cols) + "\n")
        for i in np.where(dom)[0]:
            f.write(f"  {freq[i]:>12.4f}" + "".join(f"{smooth[c][i]:>16.6e}" for c in cols) + "\n")
    return path
