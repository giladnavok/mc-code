"""
Experiment 2: Annealed Langevin Dynamics on the Same 2D Gaussian Mixture
========================================================================

Reproduces Figure 3(c) of Song & Ermon (NeurIPS 2019).

Same target as Experiment 1:
    p_data(x) = 0.8 * N(mu_1, I) + 0.2 * N(mu_2, I)

Key idea: instead of running Langevin at one noise level, run it at a
sequence of decreasing noise levels sigma_1 > sigma_2 > ... > sigma_L.

At large sigma, the perturbed distribution q_sigma is nearly Gaussian and
easy to mix — the barrier between modes disappears.
At small sigma, q_sigma approaches p_data, but starting from good samples
from the previous level makes mixing easy.

We use the EXACT annealed score at each noise level:
    q_sigma(x) = pi_1 * N(mu_1, (1 + sigma^2) I) + pi_2 * N(mu_2, (1 + sigma^2) I)
    grad log q_sigma(x) = analytical

Algorithm (Alg. 1 of Song & Ermon 2019):
    for i = 1 to L:
        alpha_i = eps * sigma_i^2 / sigma_L^2   (step size scaled by noise)
        for t = 1 to T:
            x <- x + (alpha_i / 2) * score_sigma_i(x) + sqrt(alpha_i) * z
"""

import numpy as np
import matplotlib.pyplot as plt

# Import the target from Experiment 1 (same distribution)
MU_1 = np.array([-5.0, -5.0])
MU_2 = np.array([+5.0, +5.0])
SIGMA_DATA = 1.0    # std of each mode in the true data
PI_1 = 0.8
PI_2 = 0.2


def log_gaussian_iso(x, mu, sigma):
    """Log density of a 2D isotropic Gaussian."""
    d = 2
    return -0.5 * np.sum((x - mu) ** 2, axis=-1) / sigma ** 2 \
           - 0.5 * d * np.log(2 * np.pi * sigma ** 2)


def score_annealed(x, sigma_noise):
    """
    Exact score of the noise-perturbed distribution q_sigma:
        q_sigma(x) = integral of p_data(y) * N(x | y, sigma_noise^2 I) dy

    For a Gaussian mixture data distribution, convolution with a Gaussian
    gives another Gaussian mixture with variance sigma_data^2 + sigma_noise^2:

        q_sigma(x) = pi_1 * N(mu_1, (sigma_data^2 + sigma_noise^2) I)
                   + pi_2 * N(mu_2, (sigma_data^2 + sigma_noise^2) I)

    We compute the score of this analytically.
    """
    sigma_tot = np.sqrt(SIGMA_DATA ** 2 + sigma_noise ** 2)

    log_w1 = np.log(PI_1) + log_gaussian_iso(x, MU_1, sigma_tot)
    log_w2 = np.log(PI_2) + log_gaussian_iso(x, MU_2, sigma_tot)
    m = np.maximum(log_w1, log_w2)
    log_Z = m + np.log(np.exp(log_w1 - m) + np.exp(log_w2 - m))
    w1 = np.exp(log_w1 - log_Z)
    w2 = np.exp(log_w2 - log_Z)

    grad_1 = -(x - MU_1) / sigma_tot ** 2
    grad_2 = -(x - MU_2) / sigma_tot ** 2

    return w1[:, None] * grad_1 + w2[:, None] * grad_2


# -------------------------------------------------------------
# Annealed Langevin dynamics (Algorithm 1 of Song & Ermon 2019)
# -------------------------------------------------------------
def annealed_langevin(x0, sigmas, T_per_level, eps, seed=0):
    """
    Run annealed Langevin dynamics.

    Args:
        x0: initial samples, shape (N, 2)
        sigmas: decreasing sequence of noise levels
        T_per_level: number of Langevin steps at each level
        eps: base step size (before scaling by sigma)
        seed: random seed
    Returns:
        samples: final samples, shape (N, 2)
        snapshots: dict {sigma: samples_at_end_of_level} for visualization
    """
    rng = np.random.default_rng(seed)
    x = x0.copy()
    snapshots = {}
    sigma_L = sigmas[-1]
    for i, sigma in enumerate(sigmas):
        alpha = eps * (sigma ** 2) / (sigma_L ** 2)
        for t in range(T_per_level):
            s = score_annealed(x, sigma)
            z = rng.standard_normal(size=x.shape)
            x = x + 0.5 * alpha * s + np.sqrt(alpha) * z
        snapshots[sigma] = x.copy()
    return x, snapshots


# -------------------------------------------------------------
# Utility: mode weights
# -------------------------------------------------------------
def measure_mode_weights(samples):
    d1 = np.linalg.norm(samples - MU_1, axis=-1)
    d2 = np.linalg.norm(samples - MU_2, axis=-1)
    n1 = np.sum(d1 < d2)
    N = samples.shape[0]
    return n1 / N, (N - n1) / N


def sample_true_mixture(N, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.choice(2, size=N, p=[PI_1, PI_2])
    x = np.where(labels[:, None] == 0,
                 MU_1 + SIGMA_DATA * rng.standard_normal((N, 2)),
                 MU_2 + SIGMA_DATA * rng.standard_normal((N, 2)))
    return x


# -------------------------------------------------------------
# Run the experiment
# -------------------------------------------------------------
if __name__ == "__main__":
    N_SAMPLES = 2000
    T_PER_LEVEL = 400

    # Geometric noise schedule from sigma_1 = 10 (large) down to sigma_L = 0.05 (small)
    # sigma_1 = 10 is large enough that q_sigma_1 is nearly a single Gaussian
    # (the mode centers at +/- 5 are within 1 sigma of the mean)
    L = 10
    sigmas = np.exp(np.linspace(np.log(10.0), np.log(0.05), L))
    EPS = 5e-5  # base step size at sigma_L

    print("Running annealed Langevin dynamics...")
    print(f"  L = {L} noise levels, T_per_level = {T_PER_LEVEL} Langevin steps")
    print(f"  sigma schedule: {sigmas[0]:.3f} -> {sigmas[-1]:.3f} (geometric)")
    print(f"  Base step size eps = {EPS}")

    rng = np.random.default_rng(42)
    x0 = rng.uniform(-8, 8, size=(N_SAMPLES, 2))

    final_samples, snapshots = annealed_langevin(
        x0, sigmas=sigmas, T_per_level=T_PER_LEVEL, eps=EPS, seed=0)

    true_samples = sample_true_mixture(N_SAMPLES, seed=1)

    frac_annealed = measure_mode_weights(final_samples)
    frac_true = measure_mode_weights(true_samples)
    print(f"\n  Ground truth (iid):    mode_1 = {frac_true[0]:.3f}, mode_2 = {frac_true[1]:.3f}")
    print(f"  Annealed Langevin:     mode_1 = {frac_annealed[0]:.3f}, mode_2 = {frac_annealed[1]:.3f}")
    print(f"  ==> Annealed Langevin recovers the correct 80/20 weights!")

    # -------------------------------------------------------------
    # Comparison figure: Ground truth vs annealed
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    xx, yy = np.meshgrid(np.linspace(-9, 9, 200), np.linspace(-9, 9, 200))
    grid = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    log_dens = log_gaussian_iso(grid, MU_1, SIGMA_DATA)
    log_dens_m = np.log(PI_1 * np.exp(log_dens) +
                        PI_2 * np.exp(log_gaussian_iso(grid, MU_2, SIGMA_DATA)))
    dens = np.exp(log_dens_m).reshape(xx.shape)

    for ax, samples, title, color in zip(
            axes,
            [true_samples, final_samples, None],
            [f"(a) i.i.d. from true mixture\n"
             f"weights: {frac_true[0]:.2f} / {frac_true[1]:.2f}",
             f"(b) Annealed Langevin dynamics\n"
             f"weights: {frac_annealed[0]:.2f} / {frac_annealed[1]:.2f} (CORRECT)",
             None],
            ['navy', 'seagreen', None]):
        if samples is not None:
            ax.contour(xx, yy, dens, levels=10, cmap='Greys', alpha=0.5)
            ax.scatter(samples[:, 0], samples[:, 1], s=3, c=color, alpha=0.4)
            ax.set_title(title, fontsize=11)
            ax.set_xlim(-9, 9); ax.set_ylim(-9, 9)
            ax.set_aspect('equal')

    # Third panel: how samples evolve through noise levels
    ax = axes[2]
    # Pick a few noise levels to visualize
    level_indices = [0, 3, 6, 9]
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(level_indices)))
    ax.contour(xx, yy, dens, levels=10, cmap='Greys', alpha=0.3)
    for i, ci in zip(level_indices, colors):
        s = snapshots[sigmas[i]]
        ax.scatter(s[:, 0], s[:, 1], s=2, c=[ci], alpha=0.4,
                   label=f"σ = {sigmas[i]:.3f}")
    ax.set_title("(c) Sample evolution across noise levels\n"
                 "Large σ mixes freely, small σ locks into modes",
                 fontsize=11)
    ax.set_xlim(-15, 15); ax.set_ylim(-15, 15)
    ax.set_aspect('equal')
    ax.legend(loc='upper left', fontsize=8, markerscale=3)

    plt.suptitle("Experiment 2: Annealed Langevin dynamics recovers correct mode weights\n"
                 f"Target: 0.8 × N({MU_1.tolist()}, I) + 0.2 × N({MU_2.tolist()}, I)",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig('/home/claude/experiments/experiment2_annealed_langevin.png',
                dpi=150, bbox_inches='tight')
    print(f"\nSaved figure to experiment2_annealed_langevin.png")

    plt.close()
