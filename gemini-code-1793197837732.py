import numpy as np
import pandas as pd
import os
import json
import matplotlib.pyplot as plt

try:
    from funfit import fit_stretched_exponential
except ImportError:
    print("Warning: 'funfit' module not found. The validation step requires this module.")

def synthesize_kww_data(output_dir=r"C:\Users\abdel\Desktop\data_noised"):
    """
    Synthesizes stretched exponential data mimicking real laboratory multi-tau correlators.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Expanded scenarios mimicking realistic spectroscopic artifacts
    scenarios = [
        {"name": "01_ideal_liquid", "A": 1.0, "tau": 1e-3, "beta": 1.0, "y0": 0.0, "noise_base": 0.005, "t_min": 1e-6, "t_max": 1e1, "n_points": 200},
        {"name": "02_glassy_slow_relaxation", "A": 0.9, "tau": 1e2, "beta": 0.4, "y0": 1e-3, "noise_base": 0.02, "t_min": 1e-3, "t_max": 1e4, "n_points": 250},
        {"name": "03_compressed_gel", "A": 0.85, "tau": 5.0, "beta": 1.3, "y0": 0.0, "noise_base": 0.015, "t_min": 1e-2, "t_max": 1e3, "n_points": 200},
        {"name": "04_heavy_heteroscedastic_noise", "A": 1.0, "tau": 1e-1, "beta": 0.8, "y0": 0.0, "noise_base": 0.05, "t_min": 1e-5, "t_max": 1e2, "n_points": 300},
        {"name": "05_negative_baseline_artifact", "A": 1.1, "tau": 2.0, "beta": 0.65, "y0": -0.15, "noise_base": 0.01, "t_min": 1e-4, "t_max": 1e3, "n_points": 200},
        {"name": "06_truncated_decay", "A": 0.95, "tau": 5e2, "beta": 0.7, "y0": 0.0, "noise_base": 0.01, "t_min": 1e-2, "t_max": 1e2, "n_points": 150}, # Measurement stopped before tau
        {"name": "07_sparse_multi_tau", "A": 1.0, "tau": 1e-2, "beta": 0.85, "y0": 0.0, "noise_base": 0.02, "t_min": 1e-6, "t_max": 1e1, "n_points": 40},
        {"name": "08_afterpulsing_distortion", "A": 1.3, "tau": 1e-4, "beta": 0.9, "y0": 0.05, "noise_base": 0.01, "t_min": 1e-7, "t_max": 1e-1, "n_points": 200},
        {"name": "09_baseline_drift", "A": 1.0, "tau": 1.0, "beta": 0.75, "y0": -0.05, "noise_base": 0.01, "t_min": 1e-3, "t_max": 1e3, "n_points": 200, "drift_rate": -1e-4},
        {"name": "10_near_debye", "A": 1.0, "tau": 0.5, "beta": 0.98, "y0": 0.0, "noise_base": 0.005, "t_min": 1e-4, "t_max": 1e2, "n_points": 200},
        {"name": "11_extreme_stretching", "A": 0.8, "tau": 1e1, "beta": 0.25, "y0": 0.02, "noise_base": 0.01, "t_min": 1e-2, "t_max": 1e5, "n_points": 300},
        {"name": "12_noisy_truncation_at_zero", "A": 1.0, "tau": 10.0, "beta": 0.6, "y0": -0.2, "noise_base": 0.03, "t_min": 1e-2, "t_max": 1e4, "n_points": 250, "cutoff_at_zero": True}
    ]
    
    ground_truth = {}
    
    for case in scenarios:
        # Multi-tau correlators use geometric progression for lag times
        t = np.geomspace(case["t_min"], case["t_max"], case["n_points"])
        
        # Analytical KWW evaluation
        clean_signal = case["A"] * np.exp(- (t / case["tau"])**case["beta"]) + case["y0"]
        
        # Apply optional linear baseline drift
        if "drift_rate" in case:
            clean_signal += case["drift_rate"] * t
            
        # Heteroscedastic noise: noise increases as correlation decays (Poisson scaling approximation)
        noise_amplitude = case["noise_base"] * (1.0 + np.sqrt(t / case["t_max"]))
        noisy_signal = clean_signal + np.random.normal(0, noise_amplitude, size=len(t))
        
        if case.get("cutoff_at_zero", False):
            zero_crossings = np.where(noisy_signal < 0)[0]
            if len(zero_crossings) > 0:
                cutoff_idx = max(zero_crossings[0], 5) # Keep at least 5 points
                t = t[:cutoff_idx]
                noisy_signal = noisy_signal[:cutoff_idx]
                
        df = pd.DataFrame({"time": t, "correlation": noisy_signal})
        df.to_csv(os.path.join(output_dir, f"{case['name']}.csv"), index=False)
        ground_truth[case["name"]] = case
        
    with open(os.path.join(output_dir, "ground_truth.json"), "w") as f:
        json.dump(ground_truth, f, indent=4)
        
    print(f"Synthesized {len(scenarios)} experimental datasets in '{output_dir}'.")


def evaluate_fitting_pipeline(data_dir=r"C:\Users\abdel\Desktop\data_noised"):
    """
    Fits synthetic datasets and visualizes the results with embedded parameter comparison tables
    on a semilogarithmic time axis.
    """
    truth_path = os.path.join(data_dir, "ground_truth.json")
    if not os.path.exists(truth_path):
        raise FileNotFoundError("Ground truth JSON missing. Run synthesis first.")
        
    with open(truth_path, "r") as f:
        ground_truth = json.load(f)
        
    for name, truth in ground_truth.items():
        print(f"\n--- Analyzing: {name} ---")
        df = pd.read_csv(os.path.join(data_dir, f"{name}.csv"))
        time = df["time"].values
        correlation = df["correlation"].values
        
        try:
            result = fit_stretched_exponential(time, correlation)
            
            tau_fit = result.parameter_values["timescale"]
            beta_fit = result.parameter_values["stretching"]
            fitted_curve = result.predicted
            residuals = result.raw_residuals
            
            err_tau = abs(tau_fit - truth["tau"]) / truth["tau"] * 100
            err_beta = abs(beta_fit - truth["beta"]) / truth["beta"] * 100
            
            # Figure instantiation
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={'width_ratios': [2, 1]})
            
            # Correlation decay plot (semilogx)
            ax1.scatter(time, correlation, facecolors='none', edgecolors='gray', alpha=0.7, label='Synthetic Data', s=20)
            ax1.plot(time, fitted_curve, color='red', linewidth=2, label='KWW Fit')
            ax1.axhline(0, color='black', linestyle=':', linewidth=1)
            ax1.set_xscale('log')
            ax1.set_title(f"Correlation Decay: {name}", fontsize=11, fontweight='bold')
            ax1.set_xlabel(r"Lag Time $\tau$ [s]", fontsize=10)
            ax1.set_ylabel(r"$g^{(2)}(\tau) - 1$", fontsize=10)
            ax1.legend(loc='upper right')
            
            # Embedded parameter comparison table
            table_data = [
                ['Parameter', 'True', 'Fitted', 'Error (%)'],
                [r'$\tau$', f"{truth['tau']:.2e}", f"{tau_fit:.2e}", f"{err_tau:.2f}%"],
                [r'$\beta$', f"{truth['beta']:.3f}", f"{beta_fit:.3f}", f"{err_beta:.2f}%"]
            ]
            table = ax1.table(cellText=table_data, loc='lower left', cellLoc='center', bbox=[0.05, 0.05, 0.45, 0.25])
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1, 1.5)
            
            # Residuals plot (semilogx)
            ax2.scatter(time, residuals, color='blue', s=15, alpha=0.6)
            ax2.axhline(0, color='black', linestyle='-', linewidth=1)
            ax2.set_xscale('log')
            ax2.set_title("Residuals", fontsize=11, fontweight='bold')
            ax2.set_xlabel(r"Lag Time $\tau$ [s]", fontsize=10)
            ax2.set_ylim(-max(abs(residuals))*1.2, max(abs(residuals))*1.2) # Symmetric limits
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"Fitting algorithm failed on dataset {name}. Exception: {e}")

if __name__ == "__main__":
    synthesize_kww_data()
    evaluate_fitting_pipeline()