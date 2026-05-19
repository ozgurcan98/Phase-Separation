"""3D AB diblock SCFT (JAX) — body-centered cubic (BCC) spheres of A.

A genuinely 3D test problem: the density varies in *all three* spatial
directions (unlike the HEX driver, where the cylinders run along z and the
density is z-invariant).

With asymmetric composition f ~ 0.2 the A blocks form spheres that pack on
a BCC lattice. The conventional cubic unit cell has side `a` (the sphere-
to-sphere spacing) and contains TWO spheres: one at the corner (0,0,0) and
one at the body center (a/2, a/2, a/2). The MDE, density reconstruction,
free-energy, Anderson, VTK output, and snapshot machinery are all the same
as in the HEX driver — only the seed and the box differ.

Seed: canonical BCC superposition over the six lowest-order <1 1 0>-type
reciprocal vectors,
    psi(r) = sum_{G in {(110),(101),(011),(1-10),(10-1),(01-1)}}
                                cos(2*pi (G . r) / a)
which has value +6 at BOTH (0,0,0) and (a/2,a/2,a/2). The minus sign and
the equilibrium DC offset (chi_N/2)(1 - 2f) are added so SCFT only has to
shape the *pattern*, not also a global mean.

Run:
    python worked_example_diblock_3d_bcc_jax.py
    python worked_example_diblock_3d_bcc_jax.py --N 40 --N_s 150
    python worked_example_diblock_3d_bcc_jax.py --snapshot_stride 5
"""

from __future__ import annotations

import argparse
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

jax.config.update("jax_enable_x64", True)

try:
    from pyevtk.hl import imageToVTK
    _HAS_PYEVTK = True
except ImportError:
    _HAS_PYEVTK = False


# ----------------------------------------------------------------------
# 3D Strang split-step Fourier MDE  (unchanged from the HEX driver)
# ----------------------------------------------------------------------

def _wavenumbers_sq_3d(Nx, Ny, Nz, Lx, Ly, Lz):
    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(Nx, d=Lx / Nx)
    ky = 2.0 * jnp.pi * jnp.fft.fftfreq(Ny, d=Ly / Ny)
    kz = 2.0 * jnp.pi * jnp.fft.fftfreq(Nz, d=Lz / Nz)
    return (kx[:, None, None] ** 2
          + ky[None, :, None] ** 2
          + kz[None, None, :] ** 2)


def solve_mde_3d(w_seq, k2, ds):
    diff_factor = jnp.exp(-k2 * ds)
    react_half  = jnp.exp(-0.5 * ds * w_seq)

    def step(q, react_h):
        q = q * react_h
        q = jnp.real(jnp.fft.ifftn(diff_factor * jnp.fft.fftn(q)))
        q = q * react_h
        return q, q

    q0 = jnp.ones_like(w_seq[0])
    _, q_traj = lax.scan(step, q0, react_half)
    return jnp.concatenate([q0[None, ...], q_traj], axis=0)


# ----------------------------------------------------------------------
# AB diblock field sequences, density reconstruction, free energy
# ----------------------------------------------------------------------

def build_w_seq_AB_forward(w_A, w_B, f, N_s):
    s_mid = (jnp.arange(N_s) + 0.5) / N_s
    is_A  = (s_mid < f)[:, None, None, None].astype(w_A.dtype)
    return is_A * w_A[None, ...] + (1.0 - is_A) * w_B[None, ...]


def build_w_seq_AB_backward(w_A, w_B, f, N_s):
    s_mid = (jnp.arange(N_s) + 0.5) / N_s
    is_B  = (s_mid < (1.0 - f))[:, None, None, None].astype(w_A.dtype)
    return is_B * w_B[None, ...] + (1.0 - is_B) * w_A[None, ...]


def _trapz_axis0(y, dx):
    return dx * (0.5 * y[0] + jnp.sum(y[1:-1], axis=0) + 0.5 * y[-1])


def compute_densities_3d(q, q_dag, f, ds):
    N_s = q.shape[0] - 1
    k_f = int(round(f * N_s))
    integrand = q * q_dag[::-1]
    Q = jnp.mean(q[-1])
    rho_A = _trapz_axis0(integrand[: k_f + 1], ds) / Q
    rho_B = _trapz_axis0(integrand[k_f:],      ds) / Q
    return rho_A, rho_B, Q


def free_energy(w_A, w_B, rho_A, rho_B, Q, chi_N):
    interaction = chi_N * rho_A * rho_B
    field_work  = w_A * rho_A + w_B * rho_B
    return -jnp.log(Q) + jnp.mean(interaction - field_work)


# ----------------------------------------------------------------------
# BCC sphere seed (truly 3D)
# ----------------------------------------------------------------------

def bcc_sphere_seed(x, y, z, a, chi_N, f, amplitude_factor=0.3):
    """3D BCC seed: A spheres at the BCC sites of conventional cubic side `a`.

    Lowest <110>-type reciprocal-vector superposition:
        psi(r) = cos(q(x+y)) + cos(q(x+z)) + cos(q(y+z))
               + cos(q(x-y)) + cos(q(x-z)) + cos(q(y-z))
    with q = 2*pi / a. Verified to take value +6 at both (0,0,0) and
    (a/2, a/2, a/2) — the BCC corner and body-center positions.

    Seed = mean_offset - amplitude * (psi / 6), so peaks of psi correspond
    to A-rich (negative w_-) sphere centers, and the DC level matches the
    equilibrium <w_->_eq = (chi_N/2)(1 - 2f).
    """
    X, Y, Z = jnp.meshgrid(x, y, z, indexing="ij")
    q = 2.0 * jnp.pi / a
    bcc = (
        jnp.cos(q * (X + Y))
        + jnp.cos(q * (X + Z))
        + jnp.cos(q * (Y + Z))
        + jnp.cos(q * (X - Y))
        + jnp.cos(q * (X - Z))
        + jnp.cos(q * (Y - Z))
    )                                                  # in [-2, 6]
    bcc = bcc / 6.0                                    # peak +1, mean 0

    mean_offset = 0.5 * chi_N * (1.0 - 2.0 * f)
    amplitude   = 0.5 * chi_N * amplitude_factor
    return mean_offset - amplitude * bcc               # negative at peaks


# ----------------------------------------------------------------------
# SCFT step + Anderson Type-II mixing
# ----------------------------------------------------------------------

def scft_step(w_plus, w_minus, chi_N, f, N_s, ds, k2, lambda_plus):
    w_A = w_plus + w_minus
    w_B = w_plus - w_minus
    q     = solve_mde_3d(build_w_seq_AB_forward (w_A, w_B, f, N_s), k2, ds)
    q_dag = solve_mde_3d(build_w_seq_AB_backward(w_A, w_B, f, N_s), k2, ds)
    rho_A, rho_B, Q = compute_densities_3d(q, q_dag, f, ds)

    w_minus_target = -0.5 * chi_N * (rho_A - rho_B)
    w_plus_target  = w_plus + lambda_plus * ((rho_A + rho_B) - 1.0)
    w_plus_target  = w_plus_target - jnp.mean(w_plus_target)

    F = free_energy(w_A, w_B, rho_A, rho_B, Q, chi_N)
    return w_plus_target, w_minus_target, rho_A, rho_B, Q, F


def anderson_mix(X_hist, R_hist, rcond=1e-10):
    if len(X_hist) < 2:
        return X_hist[-1] + R_hist[-1]
    X  = jnp.stack(X_hist, axis=1)
    R  = jnp.stack(R_hist, axis=1)
    dX = X[:, :-1] - X[:, -1:]
    dR = R[:, :-1] - R[:, -1:]
    gamma, *_ = jnp.linalg.lstsq(dR, -R[:, -1], rcond=rcond)
    return X[:, -1] + R[:, -1] + (dX + dR) @ gamma


# ----------------------------------------------------------------------
# VTK + PVD helpers (unchanged structure from HEX driver)
# ----------------------------------------------------------------------

def _build_pointdata(rho_A, rho_B, w_plus, w_minus, Nx, Ny, Nz):
    rho_A   = np.asarray(rho_A,   dtype=np.float64)
    rho_B   = np.asarray(rho_B,   dtype=np.float64)
    w_plus  = np.asarray(w_plus,  dtype=np.float64)
    w_minus = np.asarray(w_minus, dtype=np.float64)
    w_A    = w_plus + w_minus
    w_B    = w_plus - w_minus
    incomp = rho_A + rho_B - 1.0

    def _f(arr):
        return np.asfortranarray(arr.reshape(Nx, Ny, Nz))

    return {
        "rho_A":             _f(rho_A),
        "rho_B":             _f(rho_B),
        "w_A":               _f(w_A),
        "w_B":               _f(w_B),
        "w_plus":            _f(w_plus),
        "w_minus":           _f(w_minus),
        "incompressibility": _f(incomp),
    }


def _write_snapshot_vti(path_no_ext, rho_A, rho_B, w_plus, w_minus,
                        Nx, Ny, Nz, dx, dy, dz):
    if not _HAS_PYEVTK:
        return None
    imageToVTK(
        path_no_ext,
        origin=(0.0, 0.0, 0.0),
        spacing=(dx, dy, dz),
        pointData=_build_pointdata(rho_A, rho_B, w_plus, w_minus, Nx, Ny, Nz),
    )
    return path_no_ext + ".vti"


def write_pvd(pvd_path, entries):
    lines = ['<?xml version="1.0"?>\n',
             '<VTKFile type="Collection" version="0.1">\n',
             '  <Collection>\n']
    for t, fname in entries:
        lines.append(f'    <DataSet timestep="{t}" part="0" file="{fname}"/>\n')
    lines += ['  </Collection>\n', '</VTKFile>\n']
    with open(pvd_path, "w") as f:
        f.writelines(lines)


def write_vtk(result, vtk_dir, basename="scft_3d_bcc_converged"):
    if not _HAS_PYEVTK:
        print("pyevtk not installed; skipping VTK output.")
        return None
    os.makedirs(vtk_dir, exist_ok=True)
    vti_path = _write_snapshot_vti(
        os.path.join(vtk_dir, basename),
        result["rho_A"], result["rho_B"], result["w_plus"], result["w_minus"],
        result["Nx"], result["Ny"], result["Nz"],
        result["dx"], result["dy"], result["dz"])
    print(f"VTK written: {vti_path}")
    return vti_path


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------

def scft_run_3d_bcc(chi_N=20.0, f=0.2, a=4.5,
                    N=32, N_s=100,
                    m=5, alpha=1.0, tol=1e-7, max_iter=400,
                    lambda_plus=None, verbose=True,
                    snapshot_dir=None, snapshot_stride=0):
    """Run the 3D SCFT loop for the BCC sphere phase on a cubic box."""
    if lambda_plus is None:
        lambda_plus = chi_N

    Lx = Ly = Lz = a
    Nx = Ny = Nz = N

    ds = 1.0 / N_s
    k2 = _wavenumbers_sq_3d(Nx, Ny, Nz, Lx, Ly, Lz)

    x = jnp.arange(Nx) * (Lx / Nx)
    y = jnp.arange(Ny) * (Ly / Ny)
    z = jnp.arange(Nz) * (Lz / Nz)

    w_minus = bcc_sphere_seed(x, y, z, a, chi_N, f)
    w_plus  = jnp.zeros((Nx, Ny, Nz))

    N_dof = Nx * Ny * Nz

    @jax.jit
    def step_fn(wp, wm):
        return scft_step(wp, wm, chi_N, f, N_s, ds, k2, lambda_plus)

    X_hist, R_hist = [], []
    residual_history, F_history = [], []
    rho_A = rho_B = None
    Q = jnp.nan
    last_F = None

    snapshots_on = (snapshot_stride > 0 and snapshot_dir is not None
                    and _HAS_PYEVTK)
    if snapshots_on:
        os.makedirs(snapshot_dir, exist_ok=True)
    snapshot_entries = []
    snap_dx, snap_dy, snap_dz = Lx / Nx, Ly / Ny, Lz / Nz
    pvd_path = (os.path.join(snapshot_dir, "evolution.pvd")
                if snapshots_on else None)

    def _maybe_snapshot(it, rho_A, rho_B, w_plus, w_minus, force=False):
        if not snapshots_on:
            return
        if not (force or it % snapshot_stride == 0):
            return
        basename = f"snapshot_{it:06d}"
        _write_snapshot_vti(
            os.path.join(snapshot_dir, basename),
            rho_A, rho_B, w_plus, w_minus,
            Nx, Ny, Nz, snap_dx, snap_dy, snap_dz)
        snapshot_entries.append((it, basename + ".vti"))
        write_pvd(pvd_path, snapshot_entries)

    t0 = time.perf_counter()
    for it in range(max_iter):
        wp_tgt, wm_tgt, rho_A, rho_B, Q, F = step_fn(w_plus, w_minus)
        rp = wp_tgt - w_plus
        rm = wm_tgt - w_minus
        res = float(jnp.maximum(jnp.max(jnp.abs(rp)), jnp.max(jnp.abs(rm))))
        residual_history.append(res)
        F_history.append(float(F))

        _maybe_snapshot(it, rho_A, rho_B, w_plus, w_minus)

        x_stack = jnp.concatenate([w_plus.ravel(), w_minus.ravel()])
        r_stack = alpha * jnp.concatenate([rp.ravel(), rm.ravel()])
        X_hist.append(x_stack); R_hist.append(r_stack)
        if len(X_hist) > m:
            X_hist.pop(0); R_hist.pop(0)

        x_new   = anderson_mix(X_hist, R_hist)
        w_plus  = x_new[:N_dof].reshape(Nx, Ny, Nz)
        w_minus = x_new[N_dof:].reshape(Nx, Ny, Nz)

        last_F = F
        if verbose and (it < 5 or it % 5 == 0 or res < tol):
            print(f"  iter {it:3d}  residual = {res:.3e}   F = {float(F):.6f}")
        if res < tol:
            break
    wall = time.perf_counter() - t0

    if snapshots_on and (len(snapshot_entries) == 0
                         or snapshot_entries[-1][0] != it):
        _maybe_snapshot(it, rho_A, rho_B, w_plus, w_minus, force=True)
    if snapshots_on:
        print(f"snapshots written: {len(snapshot_entries)} VTIs + {pvd_path}")

    converged = res < tol
    incompressibility = float(jnp.max(jnp.abs(rho_A + rho_B - 1.0)))
    rho_A_mean = float(jnp.mean(rho_A))
    if verbose:
        print(f"\nconverged: {converged}, iters: {it + 1}")
        print(f"F          = {float(last_F):.6f}")
        print(f"Q          = {float(Q):.6f}")
        print(f"rho_A in [{float(rho_A.min()):.4f}, {float(rho_A.max()):.4f}]")
        print(f"<rho_A>    = {rho_A_mean:.6f}  (target f = {f})")
        print(f"|rho_A + rho_B - 1| max = {incompressibility:.3e}")
        print(f"wall time  : {wall:.2f}s ({(it + 1) / wall:.1f} iter/s)")

    return dict(
        converged=converged, iters=it + 1, residual=res,
        F=float(last_F), Q=float(Q),
        rho_A=rho_A, rho_B=rho_B,
        w_plus=w_plus, w_minus=w_minus,
        x=x, y=y, z=z,
        Lx=Lx, Ly=Ly, Lz=Lz, a=a,
        Nx=Nx, Ny=Ny, Nz=Nz,
        ds=ds, dx=Lx / Nx, dy=Ly / Ny, dz=Lz / Nz,
        chi_N=chi_N, f=f, N_s=N_s,
        rho_A_mean=rho_A_mean,
        incompressibility=incompressibility,
        residual_history=residual_history,
        F_history=F_history,
        wall_time=wall,
    )


# ----------------------------------------------------------------------
# Visualization (orthogonal slices + convergence)
# ----------------------------------------------------------------------

def plot_slices(result, save_path=None, show=True):
    """Three slices through the body-center sphere + a convergence panel.

    For BCC, the slice z = Lz/2 (= a/2) cuts through the body-center sphere
    cleanly; the slices y = Ly/2 and x = Lx/2 each also pass through it.
    A second slice at z = 0 catches the corner sphere (visible as quarter
    discs at the four corners, by periodicity).
    """
    import matplotlib.pyplot as plt

    rho_A = np.asarray(result["rho_A"])
    Lx, Ly, Lz = result["Lx"], result["Ly"], result["Lz"]
    Nx, Ny, Nz = result["Nx"], result["Ny"], result["Nz"]
    ix, iy, iz = Nx // 2, Ny // 2, Nz // 2

    res_h = np.asarray(result["residual_history"])
    F_h   = np.asarray(result["F_history"])

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    kw = dict(origin="lower", cmap="RdBu_r", vmin=0.0, vmax=1.0)

    # Body-center sphere: xy slice at z = a/2
    ax = axes[0, 0]
    im = ax.imshow(rho_A[:, :, iz].T, extent=[0, Lx, 0, Ly], aspect="equal", **kw)
    ax.set_xlabel(r"$x\ /\ R_g$"); ax.set_ylabel(r"$y\ /\ R_g$")
    ax.set_title(r"$\rho_A$ on $z = L_z/2$  (through body-center sphere)")
    fig.colorbar(im, ax=ax, label=r"$\rho_A$")

    # Same xy plane but at z = 0 (catches corner sphere by periodicity)
    ax = axes[0, 1]
    im = ax.imshow(rho_A[:, :, 0].T, extent=[0, Lx, 0, Ly], aspect="equal", **kw)
    ax.set_xlabel(r"$x\ /\ R_g$"); ax.set_ylabel(r"$y\ /\ R_g$")
    ax.set_title(r"$\rho_A$ on $z = 0$  (through corner sphere)")
    fig.colorbar(im, ax=ax, label=r"$\rho_A$")

    # xz slice at y = a/2 (cuts both spheres along a diagonal line)
    ax = axes[0, 2]
    im = ax.imshow(rho_A[:, iy, :].T, extent=[0, Lx, 0, Lz], aspect="equal", **kw)
    ax.set_xlabel(r"$x\ /\ R_g$"); ax.set_ylabel(r"$z\ /\ R_g$")
    ax.set_title(r"$\rho_A$ on $y = L_y/2$")
    fig.colorbar(im, ax=ax, label=r"$\rho_A$")

    # yz slice at x = a/2
    ax = axes[1, 0]
    im = ax.imshow(rho_A[ix, :, :].T, extent=[0, Ly, 0, Lz], aspect="equal", **kw)
    ax.set_xlabel(r"$y\ /\ R_g$"); ax.set_ylabel(r"$z\ /\ R_g$")
    ax.set_title(r"$\rho_A$ on $x = L_x/2$")
    fig.colorbar(im, ax=ax, label=r"$\rho_A$")

    # Diagonal slice: rho_A along the (1,1,1) body-diagonal — should peak
    # at both ends (corner and body-center spheres).
    n_diag = min(Nx, Ny, Nz)
    diag_idx = np.arange(n_diag)
    rho_diag = rho_A[diag_idx, diag_idx, diag_idx]
    diag_s   = diag_idx * np.sqrt(3.0) * (Lx / Nx)
    ax = axes[1, 1]
    ax.plot(diag_s, rho_diag, "b-", lw=2)
    ax.set_xlabel(r"arc length along (1,1,1) body diagonal $/\ R_g$")
    ax.set_ylabel(r"$\rho_A$")
    ax.set_title("Density along corner→body-center→corner line")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    # Convergence
    ax = axes[1, 2]
    iters = np.arange(len(res_h))
    ax.semilogy(iters, res_h, "b-", lw=2, label="residual")
    ax.set_xlabel("iteration"); ax.set_ylabel("residual", color="b")
    ax.tick_params(axis="y", labelcolor="b")
    ax2 = ax.twinx()
    ax2.plot(iters, F_h, "r-", lw=1.5, label="F")
    ax2.set_ylabel("F per chain", color="r")
    ax2.tick_params(axis="y", labelcolor="r")
    ax.set_title(f"Convergence ({len(iters)} iters)")
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"3D AB diblock SCFT — BCC spheres  |  $\\chi N$={result['chi_N']:.1f}, "
        f"f={result['f']:.2f}, a={result['a']:.3f} $R_g$, "
        f"grid={Nx}³  |  F={result['F']:.6f}",
        fontsize=11)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
        print(f"slice plot saved to {save_path}")
    if show:
        plt.show()
    return fig


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="3D AB diblock SCFT (JAX) — BCC sphere phase, VTK output")
    parser.add_argument("--chi_N", type=float, default=20.0)
    parser.add_argument("--f",     type=float, default=0.2,
                        help="A-block fraction; small (~0.2) => A spheres")
    parser.add_argument("--a",     type=float, default=4.5,
                        help="Cubic side / sphere-sphere spacing in R_g")
    parser.add_argument("--N",     type=int, default=32,
                        help="Grid points per axis (Nx=Ny=Nz=N)")
    parser.add_argument("--N_s",   type=int, default=100)
    parser.add_argument("--m",     type=int, default=5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--tol",   type=float, default=1e-7)
    parser.add_argument("--max_iter", type=int, default=400)
    parser.add_argument("--lambda_plus", type=float, default=None)
    parser.add_argument("--vtk_dir", type=str, default="scft_3d_bcc_vtk")
    parser.add_argument("--no_vtk",  action="store_true")
    parser.add_argument("--snapshot_stride", type=int, default=0,
                        help="If > 0, write a VTI snapshot every N iters "
                             "(plus the final iter) for ParaView time scrubbing.")
    parser.add_argument("--snapshot_dir", type=str, default=None,
                        help="Directory for snapshot VTIs "
                             "(default: <vtk_dir>/evolution)")
    parser.add_argument("--no_plot", action="store_true")
    parser.add_argument("--save_plot", type=str, default=None)
    args = parser.parse_args()

    snap_dir = args.snapshot_dir
    if args.snapshot_stride > 0 and snap_dir is None:
        snap_dir = os.path.join(args.vtk_dir, "evolution")

    print(f"chi_N={args.chi_N}  f={args.f}  a={args.a} R_g  "
          f"grid={args.N}³  N_s={args.N_s}  m={args.m}  tol={args.tol:.1e}\n")

    res = scft_run_3d_bcc(
        chi_N=args.chi_N, f=args.f, a=args.a,
        N=args.N, N_s=args.N_s, m=args.m, alpha=args.alpha,
        tol=args.tol, max_iter=args.max_iter,
        lambda_plus=args.lambda_plus,
        snapshot_dir=snap_dir,
        snapshot_stride=args.snapshot_stride,
    )

    if not args.no_vtk:
        write_vtk(res, args.vtk_dir)

    if (not args.no_plot) or (args.save_plot is not None):
        plot_slices(res, save_path=args.save_plot, show=not args.no_plot)


if __name__ == "__main__":
    main()
