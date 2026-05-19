# 3D AB Diblock SCFT — BCC Sphere Phase

Companion notes to [worked_example_diblock_3d_bcc_jax.py](worked_example_diblock_3d_bcc_jax.py).
This document lists every equation the script solves, the problem geometry it
imposes, and every parameter (defaults and CLI flags).

All lengths are in units of the unperturbed radius of gyration $R_g$ of a single
diblock chain; all energies are in units of $k_B T$ per chain.

---

## 1. Physical model

AB diblock copolymer melt in the standard incompressible mean-field SCFT
description. A chain of contour length $1$ (normalized) is partitioned into an
A-block on $s \in [0, f]$ and a B-block on $s \in [f, 1]$. Two real fields act
on the chain:

- $w_A(\mathbf{r})$: chemical potential field felt by A monomers.
- $w_B(\mathbf{r})$: chemical potential field felt by B monomers.

For numerical conditioning the iteration uses the pressure/exchange
parametrization

$$
w_+ \;=\; \tfrac{1}{2}\,(w_A + w_B), \qquad
w_- \;=\; \tfrac{1}{2}\,(w_A - w_B),
$$

so $w_A = w_+ + w_-$ and $w_B = w_+ - w_-$.

---

## 2. Modified diffusion equation (MDE) for the propagator

The forward propagator $q(\mathbf{r}, s)$ obeys

$$
\frac{\partial q}{\partial s}
\;=\; \nabla^2 q \;-\; w(\mathbf{r}, s)\, q,
\qquad
q(\mathbf{r}, 0) = 1,
$$

with the AB step potential

$$
w(\mathbf{r}, s) =
\begin{cases}
w_A(\mathbf{r}), & 0 \le s < f, \\
w_B(\mathbf{r}), & f \le s \le 1.
\end{cases}
$$

The backward propagator $q^{\dagger}(\mathbf{r}, s)$ satisfies the same
equation with the contour-reversed field:

$$
w^{\dagger}(\mathbf{r}, s) =
\begin{cases}
w_B(\mathbf{r}), & 0 \le s < 1-f, \\
w_A(\mathbf{r}), & 1-f \le s \le 1.
\end{cases}
$$

### 2.1 Strang split-step Fourier integrator

One contour step of size $\Delta s = 1 / N_s$ is advanced by

$$
q^{(n+1)}
\;=\;
e^{-\tfrac{1}{2}\Delta s\,w}\;
\mathcal{F}^{-1}\!\bigl[\,e^{-\Delta s\,k^2}\,\mathcal{F}[\,
e^{-\tfrac{1}{2}\Delta s\,w}\,q^{(n)}\,]\,\bigr],
$$

with $k^2 = k_x^2 + k_y^2 + k_z^2$ computed on the FFT grid:

$$
k_\alpha \;=\; 2\pi\,\text{fftfreq}(N_\alpha,\; L_\alpha / N_\alpha),
\qquad \alpha \in \{x, y, z\}.
$$

The factor $e^{-\Delta s\,k^2}$ uses the **full** step because the reaction
factor is split in half before and after (this is the Strang second-order
form). Code: [solve_mde_3d](worked_example_diblock_3d_bcc_jax.py#L61-L73).

---

## 3. Density reconstruction

Single-chain partition function (volume average):

$$
Q \;=\; \frac{1}{V}\!\int q(\mathbf{r}, 1)\, d\mathbf{r}.
$$

Block densities:

$$
\rho_A(\mathbf{r}) \;=\; \frac{1}{Q}\!\int_0^{f} q(\mathbf{r}, s)\,
                                                q^{\dagger}(\mathbf{r}, 1-s)\, ds,
\qquad
\rho_B(\mathbf{r}) \;=\; \frac{1}{Q}\!\int_{f}^{1} q(\mathbf{r}, s)\,
                                                q^{\dagger}(\mathbf{r}, 1-s)\, ds.
$$

The integrals are evaluated by the **trapezoidal rule** on the contour grid
$s_n = n\,\Delta s$, $n = 0, \dots, N_s$, with $k_f = \mathrm{round}(f\,N_s)$
splitting the contour. Code:
[compute_densities_3d](worked_example_diblock_3d_bcc_jax.py#L96-L103).

---

## 4. Free energy per chain

$$
\beta F[\,w_+, w_-\,]
\;=\;
-\ln Q
\;+\;
\bigl\langle\, \chi N\,\rho_A\rho_B
\;-\; w_A\rho_A \;-\; w_B\rho_B \,\bigr\rangle_V,
$$

where $\langle \cdot \rangle_V$ is the volume average over the periodic box.
Code: [free_energy](worked_example_diblock_3d_bcc_jax.py#L106-L109).

---

## 5. Saddle-point (SCFT) equations and updates

Setting $\delta F / \delta w_- = 0$ and $\delta F / \delta w_+ = 0$ gives the
mean-field conditions

$$
w_-^{*}(\mathbf{r}) \;=\; -\tfrac{1}{2}\,\chi N\,\bigl(\rho_A - \rho_B\bigr),
\qquad
\rho_A(\mathbf{r}) + \rho_B(\mathbf{r}) \;=\; 1
\quad\text{(incompressibility)}.
$$

The iteration uses

$$
\boxed{\;
w_-^{\text{tgt}}
\;=\; -\tfrac{1}{2}\,\chi N\,(\rho_A - \rho_B),\qquad
w_+^{\text{tgt}}
\;=\; w_+ \;+\; \lambda_+\,(\rho_A + \rho_B - 1),
\;}
$$

followed by a **zero-mean gauge** projection on $w_+$:
$w_+^{\text{tgt}} \leftarrow w_+^{\text{tgt}} - \langle w_+^{\text{tgt}}\rangle_V$.
This fixes the constant mode that $\delta F / \delta w_+ = 0$ leaves free.
Code: [scft_step](worked_example_diblock_3d_bcc_jax.py#L150-L162).

### 5.1 Anderson Type-II mixing

Stack the joint field as $x_k = (w_+^{(k)}, w_-^{(k)})$ flattened, and the
residual as $r_k = \alpha\bigl(x_k^{\text{tgt}} - x_k\bigr)$.
For history depth $m$, define

$$
\Delta X_k = [\,x_{k-m+1} - x_k,\,\dots,\,x_{k-1} - x_k\,],
\qquad
\Delta R_k = [\,r_{k-m+1} - r_k,\,\dots,\,r_{k-1} - r_k\,],
$$

solve the least-squares problem

$$
\gamma^{*} \;=\; \arg\min_{\gamma}\; \bigl\|\,\Delta R_k\,\gamma + r_k\,\bigr\|_2^2,
$$

and update

$$
x_{k+1} \;=\; x_k \;+\; r_k \;+\; (\Delta X_k + \Delta R_k)\,\gamma^{*}.
$$

Code: [anderson_mix](worked_example_diblock_3d_bcc_jax.py#L165-L173).

The scalar convergence criterion is

$$
\mathrm{res}_k \;=\; \max\bigl(\,
\|w_+^{\text{tgt}} - w_+^{(k)}\|_\infty,\;
\|w_-^{\text{tgt}} - w_-^{(k)}\|_\infty
\,\bigr) \;<\; \text{tol}.
$$

---

## 6. Geometry, target morphology, and the BCC seed

### 6.1 Cubic conventional unit cell

The simulation domain is a single **conventional cubic** BCC unit cell:

$$
L_x = L_y = L_z = a, \qquad N_x = N_y = N_z = N,
$$

with grid spacing $\Delta x = \Delta y = \Delta z = a / N$. The cell contains
exactly two A-sphere centers — one at the corner $(0,0,0)$ and one at the body
center $(a/2, a/2, a/2)$ — periodically continued by the cubic boundaries.

### 6.2 BCC seed (symmetry imposed via initial condition)

The seed for $w_-$ is built from the six lowest-order $\langle 1\,1\,0\rangle$
reciprocal vectors of the BCC lattice with $q = 2\pi/a$:

$$
\psi(\mathbf{r})
\;=\;
\cos\!\bigl(q(x+y)\bigr) + \cos\!\bigl(q(x+z)\bigr) + \cos\!\bigl(q(y+z)\bigr)
\;+\; \cos\!\bigl(q(x-y)\bigr) + \cos\!\bigl(q(x-z)\bigr) + \cos\!\bigl(q(y-z)\bigr).
$$

$\psi$ takes its maximum value $+6$ at **both** $(0,0,0)$ and
$(a/2, a/2, a/2)$. Normalize and shift:

$$
\widetilde{\psi}(\mathbf{r}) \;=\; \psi(\mathbf{r}) / 6
\qquad\Longrightarrow\qquad
\widetilde{\psi}_{\max} = +1, \quad \langle \widetilde\psi\,\rangle_V = 0.
$$

The seed itself is

$$
w_-^{(0)}(\mathbf{r})
\;=\; \underbrace{\tfrac{1}{2}\,\chi N\,(1 - 2f)}_{\text{equilibrium DC level}}
\;-\; \underbrace{\tfrac{1}{2}\,\chi N\,\eta}_{\text{pattern amplitude}}
        \;\widetilde{\psi}(\mathbf{r}),
\qquad
w_+^{(0)}(\mathbf{r}) \;\equiv\; 0,
$$

with $\eta = $ `amplitude_factor` $= 0.3$ (default). The minus sign makes
$w_-^{(0)}$ smallest (most negative) at the BCC sphere sites, which makes $w_A$
small there and drives A accumulation. The DC offset
$\langle w_- \rangle_{\text{eq}} = (\chi N / 2)(1 - 2f)$ is the
analytically-known equilibrium mean of $w_-$ for an AB melt — pre-loading it
means SCFT only has to converge the *shape*, not also the global level.
Code: [bcc_sphere_seed](worked_example_diblock_3d_bcc_jax.py#L116-L143).

---

## 7. Parameters

### 7.1 Physical parameters (defaults)

| Symbol     | CLI flag    | Default        | Meaning                                                                                  |
| ---------- | ----------- | -------------- | ---------------------------------------------------------------------------------------- |
| $\chi N$   | `--chi_N`   | $20.0$         | Flory–Huggins parameter × chain length. $\chi N \gtrsim 17.5$ is needed for BCC at $f = 0.2$. |
| $f$        | `--f`       | $0.2$          | A-block fraction. Small $f$ ($\sim 0.2$) places the equilibrium morphology in the BCC window. |
| $a$        | `--a`       | $4.5\,R_g$     | Cubic side = nearest-neighbor sphere spacing along the cube edge. **Not** minimized — fixed input. |

### 7.2 Discretization parameters

| Symbol         | CLI flag   | Default | Meaning                                                                       |
| -------------- | ---------- | ------- | ----------------------------------------------------------------------------- |
| $N$            | `--N`      | $32$    | Grid points per axis ($N_x = N_y = N_z = N$); total DoF $= 2 \cdot N^3$.       |
| $N_s$          | `--N_s`    | $100$   | Contour discretization; $\Delta s = 1/N_s$.                                   |

### 7.3 Iteration parameters

| Symbol         | CLI flag         | Default | Meaning                                                                                   |
| -------------- | ---------------- | ------- | ----------------------------------------------------------------------------------------- |
| $m$            | `--m`            | $5$     | Anderson history depth.                                                                   |
| $\alpha$       | `--alpha`        | $1.0$   | Pre-conditioning scale on the residual fed into Anderson.                                 |
| $\text{tol}$   | `--tol`          | $10^{-7}$ | $\ell_\infty$ residual tolerance on the joint $(w_+, w_-)$ update.                       |
| `max_iter`     | `--max_iter`     | $400$   | Hard iteration cap.                                                                       |
| $\lambda_+$    | `--lambda_plus`  | `chi_N` | Step size for the pressure-field update (defaults to $\chi N$).                            |
| $\eta$         | *(none)*         | $0.3$   | Pattern amplitude scale in the seed (`amplitude_factor` — hardcoded).                      |

### 7.4 Output / runtime flags

| CLI flag              | Default                  | Meaning                                                                  |
| --------------------- | ------------------------ | ------------------------------------------------------------------------ |
| `--vtk_dir`           | `scft_3d_bcc_vtk`        | Directory for the final converged VTI file.                              |
| `--no_vtk`            | off                      | Skip the final VTI write.                                                |
| `--snapshot_stride`   | $0$                      | If $> 0$, write a VTI every $N$ iterations + final iter for ParaView.    |
| `--snapshot_dir`      | `<vtk_dir>/evolution`    | Directory for evolution snapshots.                                       |
| `--no_plot`           | off                      | Suppress the matplotlib slice figure.                                    |
| `--save_plot`         | `None`                   | If set, save the slice figure to this path.                              |

---

## 8. Outputs

For each converged run the script reports:

- $F$ per chain (final).
- $Q$ (single-chain partition function).
- $\min/\max$ of $\rho_A$ over the box.
- $\langle \rho_A \rangle_V$ — must equal $f$ to machine precision (mass balance).
- $\|\rho_A + \rho_B - 1\|_\infty$ — incompressibility residual.
- Wall-clock time and iter/s.
- Residual and free-energy histories for diagnostic plots.

The matplotlib panel shows orthogonal density slices at $z = L_z/2$,
$z = 0$, $y = L_y/2$, $x = L_x/2$ (each cutting the body-center or corner
sphere), a 1D density trace along the $(1,1,1)$ body diagonal (peaks at both
ends), and a residual / free-energy convergence curve.

The VTI file contains the volumetric fields $\rho_A, \rho_B, w_A, w_B,
w_+, w_-$, and the local incompressibility residual, suitable for ParaView
isosurface visualization.

---

## 9. Symmetry remarks

- Symmetry is **not** enforced as a hard projection per iteration. The BCC
  space group ($\text{Im}\bar{3}m$) is imposed only via (i) the seed, and
  (ii) the cubic box sized to one conventional cell.
- The deterministic FFT-based MDE plus density reconstruction preserves any
  symmetry common to the seed *and* the box, so the BCC symmetry is preserved
  up to floating-point roundoff.
- The cell parameter $a$ is **not** optimized: the reported $F$ is $F(a)$ at
  the input $a$, not $\min_a F(a)$. To find the equilibrium spacing one would
  need an outer loop sweeping $a$.
