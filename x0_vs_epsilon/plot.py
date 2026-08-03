
import numpy as np
import matplotlib.pyplot as plt

def smooth(y, window=20):
    """Applies a moving average to smooth out stochastic batch noise."""
    box = np.ones(window)/window
    return np.convolve(y, box, mode='valid')

def plot_training_comparisons():
    print("Loading matrices...")
    try:
        # Load the matrices
        recon_x0  = np.load("x0_recon_matrix_x0.npy")
        recon_eps = np.load("x0_recon_matrix_epsilon.npy")
        loss_x0   = np.load("loss_matrix_x0.npy")
        loss_eps  = np.load("loss_matrix_epsilon.npy")
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        print("Please ensure all four .npy files are in the current directory.")
        return

    # Extract the final epoch (index -1)
    final_recon_x0  = recon_x0[-1]
    final_recon_eps = recon_eps[-1]
    final_loss_x0   = loss_x0[-1]
    final_loss_eps  = loss_eps[-1]

    # Smooth the curves for clean presentation
    s_recon_x0  = smooth(final_recon_x0)
    s_recon_eps = smooth(final_recon_eps)
    s_loss_x0   = smooth(final_loss_x0)
    s_loss_eps  = smooth(final_loss_eps)
    
    t_axis = np.arange(len(s_recon_x0))

    # --- Setup Figure ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Network Capacity Allocation: Predicting $x_0$ vs. $\epsilon$", fontsize=18, y=1.02)

    # ---------------------------------------------------------
    # Plot 1: Implicit x_0 Reconstruction Error (The Common Currency)
    # ---------------------------------------------------------
    ax1.plot(t_axis, s_recon_x0, label="Target: $x_0$ (Direct Data)", color='darkred', linewidth=2.5)
    ax1.plot(t_axis, s_recon_eps, label="Target: $\epsilon$ (Noise)", color='darkblue', linewidth=2.5)
    
    ax1.set_title("Implicit Data Reconstruction Error ($||x_0 - \hat{x}_0||^2$)", fontsize=14, pad=10)
    ax1.set_xlabel("Timestep $t$ (0 = Clean Data, 1000 = Pure Noise)", fontsize=12)
    ax1.set_ylabel("Mean Squared Error (Log Scale)", fontsize=12)
    ax1.set_yscale('log')
    ax1.grid(True, which="both", ls="--", alpha=0.4)
    ax1.legend(fontsize=11)
    
    # Highlight the breakdown region
    ax1.axvspan(700, 1000, color='red', alpha=0.08, label="Signal Starvation Zone")
    ax1.text(850, ax1.get_ylim()[1]*0.1, "Catastrophic\nFailure", color='darkred', 
             ha='center', va='top', fontsize=12, fontweight='bold')

    # ---------------------------------------------------------
    # Plot 2: Raw Target Optimization Loss
    # ---------------------------------------------------------
    ax2.plot(t_axis, s_loss_x0, label="Loss calculating $x_0$", color='darkred', linewidth=2.5)
    ax2.plot(t_axis, s_loss_eps, label="Loss calculating $\epsilon$", color='darkblue', linewidth=2.5)
    
    ax2.set_title("Raw Objective Loss (What the Optimizer Sees)", fontsize=14, pad=10)
    ax2.set_xlabel("Timestep $t$ (0 = Clean Data, 1000 = Pure Noise)", fontsize=12)
    ax2.set_ylabel("Loss Magnitude", fontsize=12)
    ax2.set_yscale('log')
    ax2.grid(True, which="both", ls="--", alpha=0.4)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    plt.show()

# --- Execution ---
if __name__ == "__main__":
    plot_training_comparisons()