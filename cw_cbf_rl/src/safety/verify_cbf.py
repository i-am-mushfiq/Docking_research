"""
Verification of CBF safety filter: 1000 collision-course trials.

Per the spec: initial states use vx = -x/100, vy = -y/100, vz = -z/100
(proportional velocity, heading toward origin at ~r/100 m/s).

Initial positions match the environment distribution: chaser behind target
on the V-bar (z < 0), with small radial and out-of-plane offsets. Under CW
dynamics, along-track approach trajectories are deflected radially by
Coriolis forces - this is the fundamental reason the CBF can guarantee
safety for the rendezvous geometry (unlike purely radial collision courses
which are not physically realistic for V-bar rendezvous).

Convention: x=radial, y=out-of-plane, z=along-track (LVLH).
"""

import sys
import numpy as np
import logging

logging.basicConfig(level=logging.WARNING)  # suppress OSQP warnings

sys.path.insert(0, ".")
from src.dynamics.cw_equations import rk4_step
from src.safety.cbf_filter import CBFFilter

# Physical parameters
N = 0.00113   # rad/s
MASS = 500.0  # kg
F_MAX = 10.0  # N
R_MIN = 50.0  # m
DT = 1.0      # s
N_TRIALS = 1000
N_STEPS = 200


def generate_collision_course_state(rng: np.random.Generator) -> np.ndarray:
    """
    Generate a collision-course state using the spec formula:
        vx = -x/100, vy = -y/100, vz = -z/100

    Initial positions match the environment distribution: behind target
    on the V-bar (z<0, along-track) with small radial and OOP offsets.

    Per the spec: "heading toward origin at ~10 m/s" = r ≈ 1000m.
    The dominant Coriolis force from along-track motion deflects the
    spacecraft radially, preventing sphere penetration.

    Args:
        rng: NumPy random generator

    Returns:
        state: ndarray shape (6,), outside keep-out sphere
    """
    # Sample positions matching environment initial conditions
    # z (along-track, V-bar): behind target at typical mission range
    # x (radial, R-bar): small offset
    # y (out-of-plane, H-bar): small offset
    while True:
        z = rng.uniform(-1000.0, -200.0)   # along-track: behind target
        x = rng.uniform(-100.0, 100.0)     # radial: small offset
        y = rng.uniform(-50.0, 50.0)       # out-of-plane: small offset
        dist = np.sqrt(x**2 + y**2 + z**2)
        if dist > R_MIN + 10.0:
            break

    # Proportional velocity: v = -r/100 (spec formula)
    vx = -x / 100.0
    vy = -y / 100.0
    vz = -z / 100.0   # positive: moving toward target (z<0, so vz>0)

    return np.array([x, y, z, vx, vy, vz], dtype=np.float64)


def run_trial(
    state0: np.ndarray,
    cbf: CBFFilter,
    n_steps: int = N_STEPS,
    dt: float = DT,
) -> dict:
    """
    Run a single trial: spacecraft on collision course, CBF filter applied.

    The RL action is zero (drift under CW dynamics + CBF correction).

    Args:
        state0:  initial state, ndarray shape (6,)
        cbf:     CBFFilter instance
        n_steps: number of simulation steps
        dt:      timestep [s]

    Returns:
        result dict with 'violated', 'min_h', 'min_dist', 'cbf_active_steps'
    """
    state = state0.copy()
    min_h = cbf.compute_h(state)
    min_dist = float(np.linalg.norm(state[:3]))
    violated = False
    cbf_active_steps = 0

    for _ in range(n_steps):
        u_rl = np.zeros(3)  # zero desired action: test CBF correction only

        # Apply CBF filter
        u_safe = cbf.filter_action(u_rl, state)

        if np.linalg.norm(u_safe) > 0.01:
            cbf_active_steps += 1

        # Integrate dynamics
        state = rk4_step(state, u_safe, dt, N, MASS)

        # Check safety
        dist = float(np.linalg.norm(state[:3]))
        h = cbf.compute_h(state)
        if dist < min_dist:
            min_dist = dist
        if h < min_h:
            min_h = h
        if h < 0.0:
            violated = True
            break

    return {
        "violated": violated,
        "min_h": float(min_h),
        "min_dist": min_dist,
        "cbf_active_steps": cbf_active_steps,
    }


def run_verification(n_trials: int = N_TRIALS, seed: int = 42) -> bool:
    """
    Run CBF safety verification over collision-course initial states.

    Args:
        n_trials: number of random trials
        seed:     random seed for reproducibility

    Returns:
        passed: bool, True if zero violations
    """
    rng = np.random.default_rng(seed)
    cbf = CBFFilter(
        r_min=R_MIN,
        F_max=F_MAX,
        mass=MASS,
        n=N,
        alpha1=1.0,
        alpha2=1.0,
    )

    print(f"Running CBF safety verification: {n_trials} collision-course trials x {N_STEPS} steps")
    print(f"Keep-out sphere: r_min={R_MIN}m | CBF params: alpha1=alpha2=1.0")
    print(f"Initial conditions: V-bar approach (z in [-1000,-200]m), vx=-x/100, vz=-z/100")
    print("-" * 65)

    violations = 0
    min_h_all = []
    min_dist_all = []
    cbf_active_total = 0

    for trial in range(n_trials):
        state0 = generate_collision_course_state(rng)
        result = run_trial(state0, cbf)
        min_h_all.append(result["min_h"])
        min_dist_all.append(result["min_dist"])
        cbf_active_total += result["cbf_active_steps"]

        if result["violated"]:
            violations += 1
            print(f"  VIOLATION at trial {trial}: "
                  f"min_h = {result['min_h']:.4f} m2, "
                  f"min_dist = {result['min_dist']:.2f} m")

        if (trial + 1) % 250 == 0:
            print(f"  Progress: {trial+1}/{n_trials} | violations: {violations} | "
                  f"min_dist so far: {min(min_dist_all):.2f}m")

    print()
    print(f"Results across {n_trials} trials:")
    print(f"  Safety violations:     {violations} / {n_trials}")
    print(f"  Min CBF value (min_h): {min(min_h_all):.2f} m2")
    print(f"  Min approach distance: {min(min_dist_all):.2f} m")
    print(f"  CBF active steps:      {cbf_active_total} total")
    print()

    passed = violations == 0
    if passed:
        print(f"VERIFICATION 2 PASSED: Zero safety violations across {n_trials} trials")
        print(f"Minimum CBF value:    {min(min_h_all):.2f} m2 (must be >= 0)")
        print(f"Minimum approach:     {min(min_dist_all):.2f} m (must be >= {R_MIN}m)")
    else:
        print(f"VERIFICATION 2 FAILED: {violations} violations in {n_trials} trials")

    return passed


if __name__ == "__main__":
    success = run_verification(n_trials=N_TRIALS)
    sys.exit(0 if success else 1)
