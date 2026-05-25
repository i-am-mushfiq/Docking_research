"""
Clohessy-Wiltshire (CW) equations for spacecraft relative motion.

The CW equations describe the relative motion of a chaser spacecraft
with respect to a target spacecraft in a circular reference orbit.
They are derived by linearizing the two-body gravitational equations
in the Local Vertical Local Horizontal (LVLH) frame.

Frame convention (LVLH):
  x: radial (R-bar, positive toward Earth center)
  y: out-of-plane (H-bar, positive orbit normal)
  z: along-track (V-bar, positive in direction of orbital motion)

Equations of motion:
  ẍ - 2n·ż - 3n²·x = fx/m   (radial, in-plane coupled with z)
  ÿ +   n²·y        = fy/m   (out-of-plane, decoupled harmonic)
  z̈ + 2n·ẋ          = fz/m   (along-track, in-plane coupled with x)

Note: The in-plane state [x, z] (radial + along-track) is coupled through
Coriolis. The out-of-plane [y] oscillates independently at frequency n.
The state transition matrix Phi(t) has [x, z, vx, vz] as in-plane block
and [y, vy] as the out-of-plane block.

where n is mean motion [rad/s], [fx, fy, fz] thrust [N], m mass [kg].
"""

import numpy as np
from typing import Tuple


# Physical constants
G0 = 9.81  # m/s², standard gravity for Isp calculation


def cw_dynamics(
    state: np.ndarray,
    thrust: np.ndarray,
    n: float,
    mass: float,
) -> np.ndarray:
    """
    Compute state derivative under Clohessy-Wiltshire dynamics.

    Args:
        state:  ndarray shape (6,), [x, y, z, vx, vy, vz]
                  x, y, z in meters; vx, vy, vz in m/s
        thrust: ndarray shape (3,), [fx, fy, fz] in Newtons
        n:      float, mean motion [rad/s]
        mass:   float, chaser mass [kg]

    Returns:
        state_dot: ndarray shape (6,), [vx, vy, vz, ax, ay, az]
                     velocities [m/s], accelerations [m/s²]
    """
    state = np.asarray(state, dtype=np.float64)
    thrust = np.asarray(thrust, dtype=np.float64)
    assert state.shape == (6,), f"state must be shape (6,), got {state.shape}"
    assert thrust.shape == (3,), f"thrust must be shape (3,), got {thrust.shape}"
    assert mass > 0.0, f"mass must be positive, got {mass}"

    x, y, z, vx, vy, vz = state
    fx, fy, fz = thrust

    # CW accelerations: x=radial, y=out-of-plane, z=along-track
    # In-plane (x,z) coupled through Coriolis; y decoupled harmonic
    ax = 2.0 * n * vz + 3.0 * n**2 * x + fx / mass   # radial
    ay = -(n**2) * y + fy / mass                       # out-of-plane
    az = -2.0 * n * vx + fz / mass                    # along-track

    return np.array([vx, vy, vz, ax, ay, az], dtype=np.float64)


def rk4_step(
    state: np.ndarray,
    thrust: np.ndarray,
    dt: float,
    n: float,
    mass: float,
) -> np.ndarray:
    """
    Integrate CW dynamics one timestep using 4th-order Runge-Kutta.

    Args:
        state:  ndarray shape (6,), current state [x, y, z, vx, vy, vz]
        thrust: ndarray shape (3,), constant thrust [fx, fy, fz] in Newtons
        dt:     float, timestep [s]
        n:      float, mean motion [rad/s]
        mass:   float, chaser mass [kg]

    Returns:
        next_state: ndarray shape (6,), state at t+dt
    """
    state = np.asarray(state, dtype=np.float64)
    thrust = np.asarray(thrust, dtype=np.float64)

    def f(s):
        return cw_dynamics(s, thrust, n, mass)

    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)

    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def cw_state_transition_matrix(t: float, n: float) -> np.ndarray:
    """
    Compute the 6×6 CW state transition matrix Φ(t) for zero thrust.

    The state ordering is [x, z, vx, vz, y, vy] internally, but this
    function returns a matrix for the standard ordering [x, y, z, vx, vy, vz].

    Args:
        t: float, time elapsed [s]
        n: float, mean motion [rad/s]

    Returns:
        Phi: ndarray shape (6, 6), state transition matrix
             such that state(t) = Phi(t) @ state(0) for zero thrust
    """
    nt = n * t
    sin_nt = np.sin(nt)
    cos_nt = np.cos(nt)

    # In-plane submatrix: state [x, z, vx, vz]
    # Phi_ip[i,j] acts on column vector [x0, z0, vx0, vz0]
    Phi_ip = np.zeros((4, 4), dtype=np.float64)
    # Row 0: x(t)
    Phi_ip[0, 0] = 4.0 - 3.0 * cos_nt            # from x0
    Phi_ip[0, 1] = 0.0                             # from z0
    Phi_ip[0, 2] = sin_nt / n                      # from vx0
    Phi_ip[0, 3] = 2.0 * (1.0 - cos_nt) / n       # from vz0
    # Row 1: z(t)
    Phi_ip[1, 0] = 6.0 * (sin_nt - nt)            # from x0
    Phi_ip[1, 1] = 1.0                             # from z0
    Phi_ip[1, 2] = 2.0 * (cos_nt - 1.0) / n       # from vx0
    Phi_ip[1, 3] = (4.0 * sin_nt - 3.0 * nt) / n  # from vz0
    # Row 2: vx(t)
    Phi_ip[2, 0] = 3.0 * n * sin_nt               # from x0
    Phi_ip[2, 1] = 0.0                             # from z0
    Phi_ip[2, 2] = cos_nt                          # from vx0
    Phi_ip[2, 3] = 2.0 * sin_nt                   # from vz0
    # Row 3: vz(t)
    Phi_ip[3, 0] = 6.0 * n * (cos_nt - 1.0)       # from x0
    Phi_ip[3, 1] = 0.0                             # from z0
    Phi_ip[3, 2] = -2.0 * sin_nt                  # from vx0
    Phi_ip[3, 3] = 4.0 * cos_nt - 3.0             # from vz0

    # Out-of-plane submatrix: state [y, vy]
    Phi_op = np.zeros((2, 2), dtype=np.float64)
    Phi_op[0, 0] = cos_nt           # from y0
    Phi_op[0, 1] = sin_nt / n       # from vy0
    Phi_op[1, 0] = -n * sin_nt      # from y0
    Phi_op[1, 1] = cos_nt           # from vy0

    # Assemble full 6×6 matrix in order [x, y, z, vx, vy, vz]
    # In-plane indices in full state: x→0, z→2, vx→3, vz→5
    # Out-of-plane indices in full state: y→1, vy→4
    Phi = np.zeros((6, 6), dtype=np.float64)
    ip_idx = [0, 2, 3, 5]  # x, z, vx, vz indices in full state
    op_idx = [1, 4]        # y, vy indices in full state

    for i, gi in enumerate(ip_idx):
        for j, gj in enumerate(ip_idx):
            Phi[gi, gj] = Phi_ip[i, j]

    for i, gi in enumerate(op_idx):
        for j, gj in enumerate(op_idx):
            Phi[gi, gj] = Phi_op[i, j]

    return Phi


def cw_analytical(
    state0: np.ndarray,
    t: float,
    n: float,
) -> np.ndarray:
    """
    Compute the exact CW analytical solution at time t for zero thrust.

    Uses the state transition matrix Phi(t) to propagate the initial state.
    This serves as the ground truth for verifying numerical integrators.

    Args:
        state0: ndarray shape (6,), initial state [x, y, z, vx, vy, vz]
                  positions in meters, velocities in m/s
        t:      float, time elapsed [s]
        n:      float, mean motion [rad/s]

    Returns:
        state_t: ndarray shape (6,), state at time t [x, y, z, vx, vy, vz]
    """
    state0 = np.asarray(state0, dtype=np.float64)
    assert state0.shape == (6,), f"state0 must be shape (6,), got {state0.shape}"
    assert t >= 0.0, f"time must be non-negative, got {t}"

    Phi = cw_state_transition_matrix(t, n)
    return Phi @ state0


def compute_fuel_consumed(
    thrust_history: np.ndarray,
    dt: float,
    Isp: float = 220.0,
    g0: float = 9.81,
) -> float:
    """
    Compute total propellant mass consumed using Tsiolkovsky-based formula.

    For continuous thrust, the mass flow rate is:
      dm/dt = |F| / (Isp * g0)
    Integrated over time:
      Δm = Σ_k |F_k| * dt / (Isp * g0)

    Args:
        thrust_history: ndarray shape (N, 3) or (N,), thrust vectors [N]
                          or thrust magnitudes [N] at each timestep
        dt:             float, timestep [s]
        Isp:            float, specific impulse [s] (default: 220.0 for cold gas)
        g0:             float, standard gravity [m/s²] (default: 9.81)

    Returns:
        delta_mass: float, total propellant mass consumed [kg]
    """
    thrust_history = np.asarray(thrust_history, dtype=np.float64)
    assert Isp > 0.0, f"Isp must be positive, got {Isp}"
    assert g0 > 0.0, f"g0 must be positive, got {g0}"

    if thrust_history.ndim == 2:
        magnitudes = np.linalg.norm(thrust_history, axis=1)  # [N]
    else:
        magnitudes = np.abs(thrust_history)  # already magnitudes

    return float(np.sum(magnitudes) * dt / (Isp * g0))


# ─── JAX-accelerated version ──────────────────────────────────────────────────
try:
    import jax
    import jax.numpy as jnp

    @jax.jit
    def cw_dynamics_jax(
        state: "jax.Array",
        thrust: "jax.Array",
        n: float,
        mass: float,
    ) -> "jax.Array":
        """
        JAX-jitted CW dynamics for fast vectorized computation.

        Args:
            state:  jax array shape (6,), [x, y, z, vx, vy, vz]
            thrust: jax array shape (3,), [fx, fy, fz] in Newtons
            n:      float, mean motion [rad/s]
            mass:   float, chaser mass [kg]

        Returns:
            state_dot: jax array shape (6,), [vx, vy, vz, ax, ay, az]
        """
        x, y, z, vx, vy, vz = state
        fx, fy, fz = thrust

        ax = 2.0 * n * vz + 3.0 * n**2 * x + fx / mass
        ay = -(n**2) * y + fy / mass
        az = -2.0 * n * vx + fz / mass

        return jnp.array([vx, vy, vz, ax, ay, az])

    _JAX_AVAILABLE = True

except ImportError:
    _JAX_AVAILABLE = False

    def cw_dynamics_jax(state, thrust, n, mass):
        """Fallback to NumPy when JAX is not available."""
        return cw_dynamics(
            np.asarray(state),
            np.asarray(thrust),
            n,
            mass,
        )
