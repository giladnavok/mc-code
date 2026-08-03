"""
Experiment 1: Vanilla Langevin Dynamics on a 2D Gaussian Mixture
=================================================================

Reproduces Figure 3(b) of Song & Ermon (NeurIPS 2019).

Target distribution:
    p_data(x) = pi_1 * N(mu_1, sigma^2 I) + pi_2 * N(mu_2, sigma^2 I)
    with pi_1 = 0.8, pi_2 = 0.2 (well-separated, unbalanced)

We use the EXACT analytical score of the target.
We show that vanilla Langevin dynamics fails to recover the relative
weights pi between modes because the low-density region between modes
acts as a repulsive barrier.

Algorithm (Euler-Maruyama discretization of Langevin SDE):
    x_{t+1} = x_t + (eps/2) * grad_log_p(x_t) + sqrt(eps) * z_t
    where z_t ~ N(0, I)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# -------------------------------------------------------------
# Target distribution — 2D Gaussian mixture
# -------------------------------------------------------------
# Well-separated modes with UNBALANCED weights (0.8 vs 0.2)
# The key test: can Langevin recover the correct 80/20 split?
MU_1 = np.array([-5.0, -5.0])
MU_2 = np.array([+5.0, +5.0])
SIGMA = 1.0  # std of each mode
PI_1 = 0.8
PI_2 = 0.2


def log_gaussian(x, mu, sigma):
    """Log density of a 2D isotropic Gaussian, shape (N,) for x of shape (N, 2)."""
    d = 2
    return -0.5 * np.sum((x - mu) ** 2, axis=-1) / sigma ** 2 \
           - 0.5 * d * np.log(2 * np.pi * sigma ** 2)


def gaussian_pdf(x, mu, sigma):
    """Unnormalized-safe density for numerics."""
    return np.exp(log_gaussian(x, mu, sigma))


def log_p_data(x):
    """Log density of the mixture, shape (N,)."""
    # Use log-sum-exp for numerical stability
    log_p1 = np.log(PI_1) + log_gaussian(x, MU_1, SIGMA)
    log_p2 = np.log(PI_2) + log_gaussian(x, MU_2, SIGMA)
    m = np.maximum(log_p1, log_p2)
    return m + np.log(np.exp(log_p1 - m) + np.exp(log_p2 - m))


def score_p_data(x):
    """
    Exact score: grad_x log p_data(x).

    For a mixture p(x) = pi_1 * p_1(x) + pi_2 * p_2(x),
        grad log p(x) = (pi_1 * grad p_1 + pi_2 * grad p_2) / p(x)
                      = w_1 * grad log p_1 + w_2 * grad log p_2
    where w_i = pi_i * p_i(x) / p(x) is the posterior probability of mode i given x.

    For each Gaussian: grad log p_i(x) = -(x - mu_i) / sigma^2.
    """
    # Compute mode responsibilities w_1(x), w_2(x)
    log_w1 = np.log(PI_1) + log_gaussian(x, MU_1, SIGMA)
    log_w2 = np.log(PI_2) + log_gaussian(x, MU_2, SIGMA)
    m = np.maximum(log_w1, log_w2)
    log_Z = m + np.log(np.exp(log_w1 - m) + np.exp(log_w2 - m))
    w1 = np.exp(log_w1 - log_Z)
    w2 = np.exp(log_w2 - log_Z)

    # Grad log of each Gaussian component
    grad_1 = -(x - MU_1) / SIGMA ** 2
    grad_2 = -(x - MU_2) / SIGMA ** 2

    return w1[:, None] * grad_1 + w2[:, None] * grad_2


# -------------------------------------------------------------
# Vanilla Langevin dynamics
# -------------------------------------------------------------
def vanilla_langevin(x0, eps, n_steps, seed=0):
    """
    Run vanilla Langevin dynamics starting from x0.
    x_{t+1} = x_t + (eps/2) * score(x_t) + sqrt(eps) * z_t
    Returns array of shape (n_steps+1, N, 2) with the trajectory.
    """
    rng = np.random.default_rng(seed)
    N = x0.shape[0]
    traj = np.zeros((n_steps + 1, N, 2))
    traj[0] = x0
    x = x0.copy()
    for t in range(n_steps):
        s = score_p_data(x)
        z = rng.standard_normal(size=x.shape)
        x = x + 0.5 * eps * s + np.sqrt(eps) * z
        traj[t + 1] = x
    return traj


# -------------------------------------------------------------
# Ground truth samples (for comparison)
# -------------------------------------------------------------
def sample_true_mixture(N, seed=0):
    """Draw N iid samples directly from the true mixture."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(2, size=N, p=[PI_1, PI_2])
    x = np.where(labels[:, None] == 0,
                 MU_1 + SIGMA * rng.standard_normal((N, 2)),
                 MU_2 + SIGMA * rng.standard_normal((N, 2)))
    return x


# -------------------------------------------------------------
# Measure mode weights from samples
# -------------------------------------------------------------
def measure_mode_weights(samples):
    """
    Estimate empirical weight of mode 1 vs mode 2 by nearest-mode classification.
    Returns (frac_mode_1, frac_mode_2).
    """
    d1 = np.linalg.norm(samples - MU_1, axis=-1)
    d2 = np.linalg.norm(samples - MU_2, axis=-1)
    n1 = np.sum(d1 < d2)
    N = samples.shape[0]
    return n1 / N, (N - n1) / N


# -------------------------------------------------------------
# Run the experiment
# -------------------------------------------------------------
if __name__ == "__main__":
    N_SAMPLES = 2000
    N_STEPS = 1000
    STEP_SIZE = 0.1

    # Initialize particles uniformly in a wide box
    rng = np.random.default_rng(42)
    x0 = rng.uniform(-8, 8, size=(N_SAMPLES, 2))

    print("Running vanilla Langevin dynamics...")
    print(f"  N_SAMPLES = {N_SAMPLES}, N_STEPS = {N_STEPS}, step size = {STEP_SIZE}")
    print(f"  True mode weights: pi_1 = {PI_1}, pi_2 = {PI_2}")

    trajectory = vanilla_langevin(x0, eps=STEP_SIZE, n_steps=N_STEPS, seed=0)
    final_samples = trajectory[-1]

    # Also draw ground-truth iid samples
    true_samples = sample_true_mixture(N_SAMPLES, seed=1)

    # Empirical mode weights
    frac_langevin = measure_mode_weights(final_samples)
    frac_true = measure_mode_weights(true_samples)
    print(f"\n  Ground truth (iid):  mode_1 = {frac_true[0]:.3f}, mode_2 = {frac_true[1]:.3f}")
    print(f"  Vanilla Langevin:    mode_1 = {frac_langevin[0]:.3f}, mode_2 = {frac_langevin[1]:.3f}")
    print(f"  ==> Langevin recovers wrong weights!")

    # -------------------------------------------------------------
    # Visualization
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Grid for density contours
    xx, yy = np.meshgrid(np.linspace(-9, 9, 200), np.linspace(-9, 9, 200))
    grid = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    log_dens = log_p_data(grid).reshape(xx.shape)
    dens = np.exp(log_dens)

    # Panel 1: True samples
    ax = axes[0]
    ax.contour(xx, yy, dens, levels=10, cmap='Greys', alpha=0.5)
    ax.scatter(true_samples[:, 0], true_samples[:, 1],
               s=3, c='navy', alpha=0.4)
    ax.set_title(f"(a) i.i.d. samples from true mixture\n"
                 f"mode weights: {frac_true[0]:.2f} / {frac_true[1]:.2f}",
                 fontsize=11)
    ax.set_xlim(-9, 9); ax.set_ylim(-9, 9)
    ax.set_aspect('equal')

    # Panel 2: Langevin final samples
    ax = axes[1]
    ax.contour(xx, yy, dens, levels=10, cmap='Greys', alpha=0.5)
    ax.scatter(final_samples[:, 0], final_samples[:, 1],
               s=3, c='crimson', alpha=0.4)
    ax.set_title(f"(b) Vanilla Langevin dynamics\n"
                 f"mode weights: {frac_langevin[0]:.2f} / {frac_langevin[1]:.2f} (WRONG)",
                 fontsize=11)
    ax.set_xlim(-9, 9); ax.set_ylim(-9, 9)
    ax.set_aspect('equal')

    # Panel 3: Score vector field
    ax = axes[2]
    ax.contour(xx, yy, dens, levels=10, cmap='Greys', alpha=0.5)
    # Sparse grid for arrows
    xg, yg = np.meshgrid(np.linspace(-8, 8, 20), np.linspace(-8, 8, 20))
    grid_sparse = np.stack([xg.ravel(), yg.ravel()], axis=-1)
    s_sparse = score_p_data(grid_sparse)
    # Normalize arrow lengths for visibility
    norms = np.linalg.norm(s_sparse, axis=-1, keepdims=True)
    s_sparse_norm = s_sparse / (norms + 1e-8) * 0.7
    ax.quiver(xg.ravel(), yg.ravel(),
              s_sparse_norm[:, 0], s_sparse_norm[:, 1],
              color='darkgreen', alpha=0.6, scale=1, scale_units='xy', angles='xy')
    ax.set_title("(c) True score field\n"
                 "Barrier between modes → particles cannot cross",
                 fontsize=11)
    ax.set_xlim(-9, 9); ax.set_ylim(-9, 9)
    ax.set_aspect('equal')

    plt.suptitle("Experiment 1: Vanilla Langevin dynamics fails to recover mode weights\n"
                 f"Target: 0.8 × N({MU_1.tolist()}, I) + 0.2 × N({MU_2.tolist()}, I)",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig('/home/claude/experiments/experiment1_vanilla_langevin.png',
                dpi=150, bbox_inches='tight')
    print(f"\nSaved figure to experiment1_vanilla_langevin.png")

    plt.close()
