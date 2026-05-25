"""
Verification of CW dynamics implementation against analytical solution.

Tests RK4 numerical integration against the exact state transition matrix
Phi(t) for 100 random initial states at t = 60, 300, 900, 1800 seconds.
Required: relative error < 1e-6 at all times.
"""

import sys
import numpy as np

sys.path.insert(0, ".")
from src.dynamics.cw_equations import rk4_step, cw_analytical

# Physical parameters
N = 0.00113   # rad/s, mean motion at 400km LEO
MASS = 500.0  # kg (not used in zero-thrust verification)
DT = 1.0      # s, integration timestep

# Verification times
EVAL_TIMES = [60.0, 300.0, 900.0, 1800.0]  # seconds
REL_ERROR_THRESHOLD = 1e-6


def propagate_rk4(state0: np.ndarray, t_final: float, dt: float = DT) -> np.ndarray:
    """Propagate state with zero thrust using RK4."""
    state = state0.copy()
    thrust = np.zeros(3)
    steps = int(round(t_final / dt))
    for _ in range(steps):
        state = rk4_step(state, thrust, dt, N, MASS)
    return state


def compute_relative_error(numerical: np.ndarray, analytical: np.ndarray) -> float:
    """
    Compute relative error between numerical and analytical solutions.

    Uses the analytical solution norm as the reference denominator,
    with a small floor to avoid division by near-zero.
    """
    ref_norm = max(np.linalg.norm(analytical), 1e-8)
    abs_error = np.linalg.norm(numerical - analytical)
    return abs_error / ref_norm


def run_verification(n_trials: int = 100, seed: int = 42) -> bool:
    """
    Verify RK4 against analytical CW solution.

    Args:
        n_trials: number of random initial states to test
        seed:     random seed for reproducibility

    Returns:
        passed: bool, True if all tests pass
    """
    rng = np.random.default_rng(seed)
    all_passed = True
    max_error = 0.0

    # Sample random initial states in realistic ranges
    # [x, y, z, vx, vy, vz] in meters and m/s
    states0 = rng.uniform(
        low=[-1000.0, -50.0, -500.0, -2.0, -0.5, -2.0],
        high=[-200.0,  50.0,  500.0,  2.0,  0.5,  2.0],
        size=(n_trials, 6),
    ).astype(np.float64)

    print(f"Running CW dynamics verification: {n_trials} trials × {len(EVAL_TIMES)} times")
    print(f"RK4 timestep: {DT} s | Relative error threshold: {REL_ERROR_THRESHOLD:.0e}")
    print("-" * 70)

    errors = {t: [] for t in EVAL_TIMES}

    for trial_idx in range(n_trials):
        state0 = states0[trial_idx]
        for t_eval in EVAL_TIMES:
            rk4_result = propagate_rk4(state0, t_eval)
            analytical_result = cw_analytical(state0, t_eval, N)
            rel_err = compute_relative_error(rk4_result, analytical_result)
            errors[t_eval].append(rel_err)

            if rel_err > REL_ERROR_THRESHOLD:
                all_passed = False
                print(f"  FAIL trial {trial_idx:3d} t={t_eval:6.0f}s: "
                      f"rel_error = {rel_err:.3e} (threshold {REL_ERROR_THRESHOLD:.0e})")
                print(f"    RK4:        {rk4_result}")
                print(f"    Analytical: {analytical_result}")

            if rel_err > max_error:
                max_error = rel_err

    # Summary
    print()
    print("Error summary (max relative error across all trials):")
    for t_eval in EVAL_TIMES:
        t_errors = errors[t_eval]
        max_t = max(t_errors)
        mean_t = np.mean(t_errors)
        status = "PASS" if max_t <= REL_ERROR_THRESHOLD else "FAIL"
        print(f"  t = {t_eval:6.0f} s: max = {max_t:.3e}, mean = {mean_t:.3e}  [{status}]")

    print()
    if all_passed:
        print(f"VERIFICATION 1 PASSED: All {n_trials} trials × {len(EVAL_TIMES)} times "
              f"within threshold {REL_ERROR_THRESHOLD:.0e}")
        print(f"Maximum relative error observed: {max_error:.3e}")
    else:
        print(f"VERIFICATION 1 FAILED: max relative error = {max_error:.3e}")

    return all_passed


if __name__ == "__main__":
    success = run_verification(n_trials=100)
    sys.exit(0 if success else 1)
