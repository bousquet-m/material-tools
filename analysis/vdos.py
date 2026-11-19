#!/usr/bin/env python3
"""
vdos.py -- vibrational density of states from a trajectory, via the FFT of the
position autocorrelation (multiplied by freq^2 to give the velocity spectrum).
Total and per-species partials, Gaussian-smoothed.

Packaged from vdos-in2o3.py: the autocorrelation_fft and gauss_smooth routines
are kept as-is; only the hardcoded trajectory/paths and the interactive figure
cells were replaced by CLI arguments and .dat output.

    vdos.py --input run=traj.xyz --dt 40 --sigma 10
    vdos.py --input dry=dry.xyz --input wet=wet.xyz --dt 40 --fmax 4000

Assumptions / hardcoded defaults (all overridable at the CLI):
  - --dt is the timestep in ATOMIC UNITS (a.u.); 1 a.u. = 0.02418885 fs. Output
    frequency is in cm^-1.
  - VDOS is taken from the position autocorrelation times freq^2 (equivalent to
    the velocity autocorrelation); overall scale is normalized to af(t=0)=1, so
    partials are rescaled by norm_species/norm_total to keep relative weights.
  - --sigma is the Gaussian smoothing width in cm^-1 (frequency domain).
"""
import argparse
import sys

import numpy as np
from ase.io import iread

from gofr import collect_files, detect_species

AU2S = 0.02418885e-15   # seconds per atomic time unit
C_CM = 299792458.0 * 100.0   # speed of light in cm/s


def autocorrelation_fft(data, dt):
    """Position autocorrelation via FFT (kept from vdos-in2o3.py).

    data: (nframes, nat, 3) positions. dt: timestep in a.u.
    Returns time(fs), af_time, freq(cm^-1), af_freq, norm.
    """
    nframes, nat, _ = data.shape
    N = 2 * nframes
    time = np.linspace(0, N * dt * AU2S, N, endpoint=False) * 1e15  # fs
    freq = np.fft.fftfreq(N, dt * AU2S) / C_CM                      # cm^-1

    af_freq = np.zeros(N, dtype="c16")
    for iat in range(nat):
        for d in range(3):
            f = np.zeros(N, dtype="c16")
            f[0:N // 2] = data[:, iat, d]
            f[N // 2:N] = data[::-1, iat, d]
            F = np.fft.fft(f)
            af_freq += np.abs(F) ** 2
    af_freq *= freq ** 2            # position -> velocity spectrum
    af_time = np.fft.ifft(af_freq)

    norm = af_time[0].real
    af_time /= af_time[0].real
    af_freq = np.fft.fft(af_time)
    return time[0:N // 2], af_time[0:N // 2], freq, af_freq, norm


def gauss_smooth(freq, af_freq, sigma=50):
    """Gaussian smoothing in the frequency domain (kept from vdos-in2o3.py)."""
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
    pos = np.stack([f.get_positions() for f in frames], axis=0)
    return pos, sym


def vdos_for_dataset(path, species, dt, sigma, pattern):
    """Total + per-species smoothed VDOS for one dataset (first file used).

    VDOS needs one continuous trajectory, so only the first matched file is used;
    extra matches are reported rather than silently dropped.
    """
    files = collect_files(path, pattern)
    if len(files) > 1:
        print(f"  [warn] {path}: {len(files)} files matched; VDOS needs a single "
              f"continuous trajectory -- using only {files[0].name} and IGNORING "
              f"{len(files) - 1} other(s). Point --input at one file to silence this.",
              file=sys.stderr)
    pos, sym = read_positions(files[0])

    _, _, freq, af_total, norm_total = autocorrelation_fft(pos, dt)
    smooth = {"total": gauss_smooth(freq, af_total, sigma).real}
    for s in species:
        mask = sym == s
        if not np.any(mask):
            continue
        _, _, _, af_s, norm_s = autocorrelation_fft(pos[:, mask, :], dt)
        af_s = af_s * (norm_s / norm_total)   # preserve relative weight
        smooth[s] = gauss_smooth(freq, af_s, sigma).real
    return freq, smooth


def write_dat(prefix, label, freq, smooth, species, fmax):
    dom = (freq >= 0) & (freq < fmax)
    cols = ["total"] + [s for s in species if s in smooth]
    path = f"{prefix}_{label}.dat"
    with open(path, "w") as f:
        f.write(f"# VDOS  dataset={label}  (freq in cm^-1)\n")
        f.write("# " + f"{'freq':>12}" + "".join(f"{'vdos_'+c:>16}" for c in cols) + "\n")
        for i in np.where(dom)[0]:
            f.write(f"  {freq[i]:>12.4f}" + "".join(f"{smooth[c][i]:>16.6e}" for c in cols) + "\n")
    print(f"  wrote {path}")


def plot_all(datasets, species, fmax, out=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10.colors
    for di, (label, (freq, smooth)) in enumerate(datasets.items()):
        dom = (freq >= 0) & (freq < fmax)
        cols = ["total"] + [s for s in species if s in smooth]
        for ci, c in enumerate(cols):
            ax.plot(freq[dom], smooth[c][dom], color=colors[di % 10],
                    ls=["-", "--", ":", "-."][ci % 4], label=f"{label} {c}")
    ax.set_xlabel(r"$\omega$ (cm$^{-1}$)")
    ax.set_ylabel("VDOS (arb. u.)")
    ax.set_title("Vibrational density of states")
    ax.legend()
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
        print(f"  wrote {out}")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", action="append", required=True, metavar="LABEL=PATH")
    p.add_argument("--dt", type=float, default=40.0, help="timestep in a.u. (default 40)")
    p.add_argument("--sigma", type=float, default=10.0, help="Gaussian width, cm^-1 (default 10)")
    p.add_argument("--fmax", type=float, default=5000.0, help="max frequency to write/plot, cm^-1")
    p.add_argument("--pattern", default="*.xyz")
    p.add_argument("-o", "--out-prefix", default="vdos")
    p.add_argument("--save-fig", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)

    parsed = []
    for spec in args.input:
        if "=" not in spec:
            p.error(f"--input must be LABEL=PATH, got {spec!r}")
        label, path = spec.split("=", 1)
        parsed.append((label, path))

    all_files = [f for _, path in parsed for f in collect_files(path, args.pattern)]
    species = detect_species(all_files, None, 1)
    print(f"species detected: {species}  (dt={args.dt} a.u., sigma={args.sigma} cm^-1)")

    datasets = {}
    for label, path in parsed:
        freq, smooth = vdos_for_dataset(path, species, args.dt, args.sigma, args.pattern)
        datasets[label] = (freq, smooth)
        write_dat(args.out_prefix, label, freq, smooth, species, args.fmax)

    if not args.no_plot:
        out = f"{args.out_prefix}.png" if args.save_fig else None
        plot_all(datasets, species, args.fmax, out=out)


if __name__ == "__main__":
    main()
