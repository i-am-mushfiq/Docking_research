"""
Control Barrier Function (CBF) safety filter for spacecraft rendezvous.

Implements a High Order CBF (HOCBF) of relative degree 2 for the
keep-out sphere constraint around the target spacecraft.

The constraint: h(x) = ||δr||² - r_min² ≥ 0

Since h has relative degree 2 (control input appears only in ḧ),
we use HOCBF which defines an auxiliary function:
    ψ₀ = h
    ψ₁ = ḣ + α₁·h

And requires: ψ̇₁ + α₂·ψ₁ ≥ 0

This yields the CBF constraint on control input u:
    (2/m)·[x,y,z]·u ≥ b(state, α₁, α₂)

At each timestep, a QP minimizes deviation from the RL policy u_RL
while satisfying this constraint and thrust magnitude bounds.

Reference: Ames et al. "Control Barrier Functions: Theory and Applications",
           ECC 2019.
"""

import logging
import warnings
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import osqp

logger = logging.getLogger(__name__)


class CBFFilter:
    """
    Control Barrier Function safety filter for spacecraft rendezvous.

    Enforces the keep-out sphere constraint h(x) = ||r||² - r_min² ≥ 0
    using a High Order CBF (HOCBF) of relative degree 2. At each step,
    solves a Quadratic Program (QP) to find the closest safe action to
    the RL policy's desired action.

    Frame: x=radial, y=out-of-plane, z=along-track (LVLH)

    Args:
        r_min:  keep-out sphere radius [m]
        F_max:  maximum thrust per axis [N]
        mass:   chaser spacecraft mass [kg]
        n:      mean motion of reference orbit [rad/s]
        alpha1: HOCBF class-K parameter (convergence rate, layer 1) [1/s]
        alpha2: HOCBF class-K parameter (convergence rate, layer 2) [1/s]
    """

    def __init__(
        self,
        r_min: float = 50.0,
        F_max: float = 10.0,
        mass: float = 500.0,
        n: float = 0.00113,
        alpha1: float = 1.0,
        alpha2: float = 1.0,
    ) -> None:
        assert r_min > 0.0, f"r_min must be positive, got {r_min}"
        assert F_max > 0.0, f"F_max must be positive, got {F_max}"
        assert mass > 0.0, f"mass must be positive, got {mass}"
        assert n > 0.0, f"n must be positive, got {n}"
        assert alpha1 > 0.0, f"alpha1 must be positive, got {alpha1}"
        assert alpha2 > 0.0, f"alpha2 must be positive, got {alpha2}"

        self.r_min = float(r_min)
        self.F_max = float(F_max)
        self.mass = float(mass)
        self.n = float(n)
        self.alpha1 = float(alpha1)
        self.alpha2 = float(alpha2)

        # Pre-build OSQP solver (warm-starting improves speed)
        self._solver = None
        self._solver_initialized = False

    def __repr__(self) -> str:
        return (
            f"CBFFilter(r_min={self.r_min}m, F_max={self.F_max}N, "
            f"mass={self.mass}kg, n={self.n:.5f}rad/s, "
            f"α₁={self.alpha1}, α₂={self.alpha2})"
        )

    def compute_h(self, state: np.ndarray) -> float:
        """
        Compute the CBF value h(x) = ||r||² - r_min².

        h(x) ≥ 0 means the spacecraft is outside (or on) the keep-out sphere.
        h(x) < 0 means a safety violation has occurred.

        Args:
            state: ndarray shape (6,), [x, y, z, vx, vy, vz] in m and m/s

        Returns:
            h: scalar CBF value [m²]
        """
        state = np.asarray(state, dtype=np.float64)
        x, y, z = state[0], state[1], state[2]
        return float(x**2 + y**2 + z**2 - self.r_min**2)

    def compute_hdot(self, state: np.ndarray) -> float:
        """
        Compute the time derivative of h: ḣ = 2(r · v).

        ḣ = 2(x·vx + y·vy + z·vz)

        This is the Lie derivative of h along the drift (uncontrolled) dynamics.
        For the keep-out sphere, ḣ < 0 means approaching the boundary,
        ḣ > 0 means moving away.

        Args:
            state: ndarray shape (6,), [x, y, z, vx, vy, vz] in m and m/s

        Returns:
            hdot: scalar [m²/s]
        """
        state = np.asarray(state, dtype=np.float64)
        x, y, z, vx, vy, vz = state
        return float(2.0 * (x * vx + y * vy + z * vz))

    def compute_b(self, state: np.ndarray) -> float:
        """
        Compute the RHS of the HOCBF constraint: (2/m)·r·u ≥ b.

        Derivation:
            h    = ||r||² - r_min²
            ḣ    = 2·(r·v)
            ḧ    = 2·||v||² + 2·(r·a)
                where a = a_cw(state) + (1/m)·u   (CW drift + control)

            Let a_cw denote the CW drift accelerations (state-dependent):
                a_cw_x = 2n·vz + 3n²·x
                a_cw_y = -n²·y
                a_cw_z = -2n·vx

            Then:
                ḧ = 2·||v||² + 2·r·a_cw + (2/m)·r·u
                         ^^^^^^^^^^^^^^^^^^^ (state dependent part = hddot_state)

            HOCBF constraint: ḧ + (α₁+α₂)·ḣ + α₁·α₂·h ≥ 0
            →  (2/m)·r·u ≥ b
            where b = -hddot_state - (α₁+α₂)·ḣ - α₁·α₂·h

        Args:
            state: ndarray shape (6,), [x, y, z, vx, vy, vz] in m and m/s

        Returns:
            b: scalar, RHS of CBF linear constraint on u [m²N/kg = m·m/s²]
        """
        state = np.asarray(state, dtype=np.float64)
        x, y, z, vx, vy, vz = state
        n = self.n

        # CBF and its first derivative
        h = self.compute_h(state)
        hdot = self.compute_hdot(state)

        # State-dependent part of ḧ (CW drift contribution, no control)
        # CW drift accelerations: x=radial, y=out-of-plane, z=along-track
        a_cw_x = 2.0 * n * vz + 3.0 * n**2 * x   # radial
        a_cw_y = -(n**2) * y                        # out-of-plane
        a_cw_z = -2.0 * n * vx                      # along-track

        # ḧ_state = 2||v||² + 2(r·a_cw)
        hddot_state = (
            2.0 * (vx**2 + vy**2 + vz**2)
            + 2.0 * (x * a_cw_x + y * a_cw_y + z * a_cw_z)
        )

        # b = -hddot_state - (α₁+α₂)·ḣ - α₁·α₂·h
        b = (
            -hddot_state
            - (self.alpha1 + self.alpha2) * hdot
            - self.alpha1 * self.alpha2 * h
        )

        return float(b)

    def filter_action(
        self,
        u_rl: np.ndarray,
        state: np.ndarray,
    ) -> np.ndarray:
        """
        Find the closest safe thrust to u_rl using a QP safety filter.

        Solves:
            minimize    ||u - u_rl||²
            subject to  (2/m)·[x,y,z]·u ≥ b(state)     (CBF constraint)
                        -F_max ≤ u_i ≤ F_max  ∀i         (thrust bounds)

        The QP is written in OSQP standard form:
            minimize    (1/2)·u'Pu + q'u
            subject to  l ≤ Au ≤ u_upper

        where P = 2·I, q = -2·u_rl, and A stacks the CBF row and box constraints.

        Args:
            u_rl:  ndarray shape (3,), desired RL thrust [fx, fy, fz] in Newtons
            state: ndarray shape (6,), current state [x, y, z, vx, vy, vz]

        Returns:
            u_safe: ndarray shape (3,), safe thrust [fx, fy, fz] in Newtons
        """
        u_rl = np.asarray(u_rl, dtype=np.float64)
        state = np.asarray(state, dtype=np.float64)
        assert u_rl.shape == (3,), f"u_rl must be shape (3,), got {u_rl.shape}"
        assert state.shape == (6,), f"state must be shape (6,), got {state.shape}"

        x, y, z = state[0], state[1], state[2]
        b = self.compute_b(state)

        # CBF constraint row: (2/m)·[x,y,z]·u ≥ b
        A_cbf = (2.0 / self.mass) * np.array([x, y, z], dtype=np.float64)

        # Build constraint matrix A (7 rows × 3 cols):
        #   Row 0: CBF constraint
        #   Rows 1-3: upper box constraints (identity)
        #   Rows 4-6: lower box constraints (negative identity)
        A_dense = np.zeros((7, 3), dtype=np.float64)
        A_dense[0, :] = A_cbf
        A_dense[1, 0] = 1.0  # u_x ≤ F_max
        A_dense[2, 1] = 1.0  # u_y ≤ F_max
        A_dense[3, 2] = 1.0  # u_z ≤ F_max
        A_dense[4, 0] = -1.0  # -u_x ≤ F_max  (i.e., u_x ≥ -F_max)
        A_dense[5, 1] = -1.0  # -u_y ≤ F_max
        A_dense[6, 2] = -1.0  # -u_z ≤ F_max

        A_sparse = sp.csc_matrix(A_dense)

        # Bounds: l ≤ Au ≤ u_upper
        l = np.array([b, -np.inf, -np.inf, -np.inf,
                      -self.F_max, -self.F_max, -self.F_max], dtype=np.float64)
        u_upper = np.array([np.inf, self.F_max, self.F_max, self.F_max,
                            np.inf, np.inf, np.inf], dtype=np.float64)

        # Objective: minimize ||u - u_rl||² = u'u - 2·u_rl'u + const
        #   P = 2·I (factor 2 for OSQP's (1/2)u'Pu convention)
        #   q = -2·u_rl  (negated because OSQP minimizes (1/2)u'Pu + q'u)
        P = sp.eye(3, format="csc", dtype=np.float64) * 2.0
        q = -2.0 * u_rl

        # Replace any +/-inf bounds (OSQP uses 1e30 as infinity)
        INF = 1e30
        l_osqp = np.where(np.isfinite(l), l, -INF)
        u_osqp = np.where(np.isfinite(u_upper), u_upper, INF)

        solver = osqp.OSQP()
        solver.setup(
            P=P,
            q=q,
            A=A_sparse,
            l=l_osqp,
            u=u_osqp,
            warm_starting=True,
            verbose=False,
            eps_abs=1e-6,
            eps_rel=1e-6,
            max_iter=4000,
            polish=True,
        )

        result = solver.solve()

        if result.info.status in ("solved", "solved_inaccurate"):
            u_safe = np.clip(
                np.asarray(result.x, dtype=np.float64),
                -self.F_max,
                self.F_max,
            )
        else:
            logger.warning(
                "OSQP failed: status='%s', state_dist=%.2fm, b=%.4f. "
                "Applying emergency braking.",
                result.info.status,
                float(np.linalg.norm(state[:3])),
                b,
            )
            # QP infeasible: apply maximum radial braking thrust
            r_vec = state[:3]
            # Maximize (2/m)*r*u by aligning thrust with r direction (away from target)
            u_safe = np.sign(r_vec) * self.F_max
            u_safe = np.clip(u_safe, -self.F_max, self.F_max)

        # ── Discrete-time one-step look-ahead hard safety check ────────────────
        # After QP solution, verify the NEXT state is safe (h ≥ 0).
        # This handles discrete-time overshoot that the continuous HOCBF
        # cannot prevent when dt = 1s.
        # If the next step would still violate, override with maximum braking.
        h_next = self._compute_h_next(state, u_safe)
        if h_next < 0.0:
            # QP solution insufficient — maximize h at next step by applying
            # maximum thrust away from origin (sign(r_i) * F_max per axis)
            r_vec = state[:3]
            u_brake = np.sign(r_vec) * self.F_max
            u_brake = np.clip(u_brake, -self.F_max, self.F_max)
            h_next_brake = self._compute_h_next(state, u_brake)
            if h_next_brake > h_next:
                u_safe = u_brake
            # If braking doesn't help either, keep current u_safe (best effort)

        return u_safe

    def _compute_h_next(self, state: np.ndarray, u: np.ndarray) -> float:
        """
        Compute h at the next timestep using RK4 integration (dt=1s).

        Used for the discrete-time look-ahead safety check. Import is
        deferred to avoid circular imports.

        Args:
            state: ndarray shape (6,), current state
            u:     ndarray shape (3,), applied thrust

        Returns:
            h_next: float, CBF value at next step
        """
        from src.dynamics.cw_equations import rk4_step
        state_next = rk4_step(state, u, 1.0, self.n, self.mass)
        return self.compute_h(state_next)

    def check_safety(self, state: np.ndarray) -> Dict[str, float]:
        """
        Compute safety metrics for the current state.

        Args:
            state: ndarray shape (6,), [x, y, z, vx, vy, vz]

        Returns:
            dict with keys:
                h:        CBF value [m²], positive means safe
                hdot:     CBF time derivative [m²/s]
                is_safe:  bool, True if h ≥ 0
                margin:   h / r_min² (normalized, 0=boundary, 1=2× radius)
        """
        h = self.compute_h(state)
        hdot = self.compute_hdot(state)
        return {
            "h": h,
            "hdot": hdot,
            "is_safe": bool(h >= 0.0),
            "margin": float(h / self.r_min**2),
        }

    def is_qp_feasible(self, state: np.ndarray) -> Tuple[bool, float]:
        """
        Check whether any u in [-F_max, F_max]³ satisfies the CBF constraint.

        The CBF constraint is: (2/m)·r·u ≥ b
        The maximum achievable LHS is: (2/m)·||r||·F_max·√3 (all thrust aligned)
        More precisely: max over u in box of (2/m)·r·u = (2/m)·||r||₁·F_max
        Actually: = (2/m) * F_max * sum(|r_i|) using l-infinity input ball
        Exact: max (2/m)·r·u for u_i∈[-F,F] = (2/m)·F·(|x|+|y|+|z|)

        Args:
            state: ndarray shape (6,)

        Returns:
            feasible: bool
            min_thrust: minimum ||u|| required [N]
        """
        state = np.asarray(state, dtype=np.float64)
        b = self.compute_b(state)
        x, y, z = state[0], state[1], state[2]

        # Maximum achievable (2/m)·r·u over the box u∈[-F,F]³
        A_cbf = (2.0 / self.mass) * np.array([x, y, z])
        max_lhs = self.F_max * np.sum(np.abs(A_cbf))

        feasible = max_lhs >= b

        # Rough minimum thrust estimate
        if feasible and b > 0.0:
            min_thrust = b / max(np.linalg.norm(A_cbf) + 1e-10, 1e-10)
        else:
            min_thrust = 0.0

        return feasible, float(min_thrust)
