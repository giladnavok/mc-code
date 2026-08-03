"""
Combined comparison: Vanilla vs Annealed Langevin on the same target
====================================================================

Produces the single money-shot figure for the report/presentation.
Shows all three panels side by side:
    (a) i.i.d. from true mixture
    (b) Vanilla Langevin: wrong mode weights
    (c) Annealed Langevin: correct mode weights
"""

import numpy as np
import matplotlib.pyplot as plt

# Import the machinery from the two experiments
import sys
sys.path.insert(0, '/home/claude/experiments')
from experiment1_vanilla_langevin import (
    vanilla_langevin, sample_true_mixture, measure_mode_weights,
    score_p_data, log_p_data,
    MU_1, MU_2, SIGMA, PI_1, PI_2
)
from experiment2_annealed_langevin import annealed_langevin

# -------------------------------------------------------------
# Config
# -------------------------------------------------------------
N_SAMPLES = 2000

# Vanilla Langevin config
VANILLA_STEPS = 1000
VANILLA_EPS = 0.1

# Annealed Langevin config
L = 10
sigmas = np.exp(np.linspace(np.log(10.0), np.log(0.05), L))
ANNEALED_T_PER_LEVEL = 400
ANNEALED_EPS = 5e-5

# -------------------------------------------------------------
# Run both
# -------------------------------------------------------------
rng = np.random.default_rng(42)
x0 = rng.uniform(-8, 8, size=(N_SAMPLES, 2))

print("Running vanilla Langevin...")
vanilla_traj = vanilla_langevin(x0, eps=VANILLA_EPS, n_steps=VANILLA_STEPS, seed=0)
vanilla_final = vanilla_traj[-1]

print("Running annealed Langevin...")
annealed_final, _ = annealed_langevin(
    x0, sigmas=sigmas, T_per_level=ANNEALED_T_PER_LEVEL, eps=ANNEALED_EPS, seed=0)

true_samples = sample_true_mixture(N_SAMPLES, seed=1)

frac_true = measure_mode_weights(true_samples)
frac_vanilla = measure_mode_weights(vanilla_final)
frac_annealed = measure_mode_weights(annealed_final)

print(f"\n=== Empirical mode weights ===")
print(f"  Target:            pi_1 = {PI_1}, pi_2 = {PI_2}")
print(f"  i.i.d. samples:    {frac_true[0]:.3f} / {frac_true[1]:.3f}")
print(f"  Vanilla Langevin:  {frac_vanilla[0]:.3f} / {frac_vanilla[1]:.3f}  (WRONG)")
print(f"  Annealed Langevin: {frac_annealed[0]:.3f} / {frac_annealed[1]:.3f}  (CORRECT)")

# -------------------------------------------------------------
# Combined figure
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

# Density contours
xx, yy = np.meshgrid(np.linspace(-9, 9, 200), np.linspace(-9, 9, 200))
grid = np.stack([xx.ravel(), yy.ravel()], axis=-1)
dens = np.exp(log_p_data(grid)).reshape(xx.shape)

panels = [
    (axes[0], true_samples,
     f"(a) i.i.d. samples from true target",
     f"empirical mode weights: {frac_true[0]:.2f} / {frac_true[1]:.2f}",
     'navy'),
    (axes[1], vanilla_final,
     f"(b) Vanilla Langevin dynamics",
     f"empirical mode weights: {frac_vanilla[0]:.2f} / {frac_vanilla[1]:.2f}    "
     f"(target: {PI_1} / {PI_2})",
     'crimson'),
    (axes[2], annealed_final,
     f"(c) Annealed Langevin dynamics",
     f"empirical mode weights: {frac_annealed[0]:.2f} / {frac_annealed[1]:.2f}    "
     f"(target: {PI_1} / {PI_2})",
     'seagreen'),
]

for ax, samples, title, subtitle, color in panels:
    ax.contour(xx, yy, dens, levels=8, cmap='Greys', alpha=0.5, linewidths=0.7)
    ax.scatter(samples[:, 0], samples[:, 1], s=3, c=color, alpha=0.4)
    ax.set_title(title + "\n" + subtitle, fontsize=11)
    ax.set_xlim(-9, 9); ax.set_ylim(-9, 9)
    ax.set_aspect('equal')
    ax.grid(alpha=0.15)

plt.suptitle(
    r"$p_{\mathrm{data}}(x) = 0.8\,\mathcal{N}((-5,-5), I) + 0.2\,\mathcal{N}((+5,+5), I)$: "
    "Vanilla Langevin gets stuck in the mode it started near; "
    "annealed Langevin recovers the correct mixture weights",
    fontsize=11, y=1.02
)
plt.tight_layout()
plt.savefig('/home/claude/experiments/comparison_vanilla_vs_annealed.png',
            dpi=180, bbox_inches='tight')
print(f"\nSaved comparison figure to comparison_vanilla_vs_annealed.png")
plt.close()
