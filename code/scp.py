"""Planar sampling with a shared approach and one recovery per contact impulse.

Run python scp.py to plot the optimized trajectories, or use
python scp.py --output paths.png to save the plot. Times are fixed, controls
are constant on each interval, and surface avoidance is enforced at nodes.
"""

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from asteroid_sampling import INITIAL_STATE, IMPULSES, MU, RADIUS, SPACECRAFT_MASS, SPIN, T_FINAL
from discretization import euler_matrices, rk4_step
from model import Asteroid, state_derivative

# State scales in m and m/s. Control is scaled by u_max.
X_SCALE = np.array([25.0, 25.0, 0.05, 0.05])


@dataclass
class Leg:
    x: np.ndarray  # (N, 4) rows of [x, y, vx, vy]
    u: np.ndarray  # (N-1, 2) thrust acceleration, m/s²
    dt: float      # s

    @property
    def delta_v(self) -> float:
        return self.dt * np.linalg.norm(self.u, axis=1).sum()

    def defect(self, asteroid: Asteroid) -> float:
        """Largest scaled error in the original nonlinear Euler dynamics."""
        dx = np.array([state_derivative(0, x, asteroid, u) for x, u in zip(self.x, self.u)])
        return np.max(np.abs((np.diff(self.x, axis=0) - self.dt * dx) / X_SCALE))


def rk4_rollout(asteroid, approach, recoveries, impulses, mass):
    """Replay controls at the SCP nodes, applying J/m at the scheduled contact time."""
    def propagate(leg, initial):
        states = np.empty(leg.x.shape)
        states[0] = initial
        for k, u in enumerate(leg.u):
            states[k + 1] = rk4_step(states[k], u, leg.dt, asteroid)
        return states

    inbound = propagate(approach, approach.x[0])
    outbound = []
    for leg, impulse in zip(recoveries, impulses, strict=True):
        # Keep the approach error in both position and velocity across the jump.
        after = inbound[-1].copy()
        after[2:] += np.asarray(impulse) / mass
        outbound.append(propagate(leg, after))
    return inbound, outbound


def convex_leg(ref, asteroid, u_max, eta):
    """Build one leg of the convex subproblem around the previous iterate."""
    x = cp.Variable(ref.x.shape)
    u = cp.Variable(ref.u.shape)
    nu = cp.Variable((len(ref.u), 4))  # virtual control in scaled state units
    r_ref = ref.x[:, :2]
    normals = r_ref / np.linalg.norm(r_ref, axis=1, keepdims=True)
    dx = cp.norm((x - ref.x) / X_SCALE, axis=1)
    du = cp.norm((u - ref.u) / u_max, axis=1)
    constraints = [
        cp.norm(u, axis=1) <= u_max,
        cp.sum(cp.multiply(normals, x[:, :2]), axis=1) >= asteroid.radius,
        dx[:-1] + du <= eta,
        dx[-1] <= eta,
    ]
    for k, r in enumerate(r_ref[:-1]):
        A, B, z = euler_matrices(r, ref.dt, asteroid)
        constraints.append(x[k + 1] == A @ x[k] + B @ u[k] + z + cp.multiply(X_SCALE, nu[k]))
    effort = ref.dt * cp.sum(cp.norm(u, axis=1))
    return x, u, effort, cp.sum(cp.abs(nu)), constraints


def solve_scp(
    asteroid=Asteroid(RADIUS, MU, SPIN), *, initial=INITIAL_STATE, site=None,
    impulses=tuple(IMPULSES), mass=SPACECRAFT_MASS, t_contact=100.0, t_final=T_FINAL,
    n_approach=21, n_recovery=46, u_max=5e-4, c_min=0.01, c_max=0.018,
    vt_max=0.005, safe_height=5.0, eta=1.0, penalty=10.0, max_iter=20, verbose=False,
) -> tuple[Leg, list[Leg]]:
    """Return the approach and recoveries in impulse order. eta stays fixed.

    All inputs use SI units. The example safe set requires safe_height above
    the site's tangent plane and nonnegative speed along its outward normal.
    """
    q = np.array([0.0, asteroid.radius]) if site is None else np.asarray(site, float)
    if q.shape != (2,) or not np.isclose(np.linalg.norm(q), asteroid.radius, rtol=0, atol=1e-8):
        raise ValueError("site must be on the surface")
    if not 0 < t_contact < t_final or min(n_approach, n_recovery) < 2:
        raise ValueError("each leg needs positive duration and at least two nodes")
    if min(mass, eta, u_max, penalty) <= 0:
        raise ValueError("mass, eta, u_max and penalty must be positive")
    n = q / asteroid.radius
    jumps = np.asarray(impulses, float) / mass
    if jumps.ndim != 2 or jumps.shape[1] != 2 or len(jumps) == 0:
        raise ValueError("provide at least one (Jx, Jy) impulse")
    dt_a = t_contact / (n_approach - 1)
    dt_r = (t_final - t_contact) / (n_recovery - 1)

    # Straight-line guesses, with the velocity jump applied at contact.
    v_guess = -0.5 * (c_min + c_max) * n
    approach = Leg(np.linspace(initial, np.r_[q, v_guess], n_approach), np.zeros((n_approach - 1, 2)), dt_a)
    target = np.r_[q + safe_height * n, 0.0, 0.0]
    recoveries = [
        Leg(np.linspace(np.r_[q, v_guess + dv], target, n_recovery), np.zeros((n_recovery - 1, 2)), dt_r)
        for dv in jumps
    ]

    previous_cost = np.inf
    for iteration in range(1, max_iter + 1):
        xa, ua, effort, slack, constraints = convex_leg(approach, asteroid, u_max, eta)
        v = xa[-1, 2:]
        c = -n @ v
        constraints += [
            xa[0] == initial, xa[-1, :2] == q,
            c_min <= c, c <= c_max, cp.norm(v + c * n) <= vt_max,
        ]
        gamma = cp.Variable()  # upper bound on every recovery's Δv
        branches = []
        for ref, dv in zip(recoveries, jumps):
            x, u, cost, virtual, bounds = convex_leg(ref, asteroid, u_max, eta)
            constraints += bounds + [
                x[0, :2] == xa[-1, :2], x[0, 2:] == v + dv,
                n @ (x[-1, :2] - q) >= safe_height, n @ x[-1, 2:] >= 0,
                cost <= gamma,
            ]
            slack += virtual
            branches.append((x, u))

        problem = cp.Problem(cp.Minimize(effort + gamma + penalty * slack), constraints)
        problem.solve(solver=cp.CLARABEL)
        if problem.status != cp.OPTIMAL:
            raise RuntimeError(f"SCP iteration {iteration}: {problem.status}")

        approach = Leg(xa.value, ua.value, dt_a)
        recoveries = [Leg(x.value, u.value, dt_r) for x, u in branches]
        cost = approach.delta_v + max(leg.delta_v for leg in recoveries)
        defect = max(leg.defect(asteroid) for leg in [approach, *recoveries])
        if verbose:
            print(f"{iteration:2d}  Δv={cost:.8f} m/s  virtual={slack.value:.2e}  defect={defect:.2e}")
        # Non-worst-case recoveries can differ between equally good solutions.
        if abs(previous_cost - cost) < 1e-7 and slack.value < 1e-7 and defect < 1e-7:
            return approach, recoveries
        previous_cost = cost

    raise RuntimeError(f"SCP did not converge in {max_iter} iterations. Use verbose=True to inspect residuals.")


if __name__ == "__main__":
    import argparse
    import matplotlib.pyplot as plt
    from plotting import plot_scp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="save the figure instead of opening a window")
    args = parser.parse_args()

    asteroid = Asteroid(RADIUS, MU, SPIN)
    approach, recoveries = solve_scp(asteroid, verbose=True)
    print(f"Contact velocity: {approach.x[-1, 2:]} m/s")
    for impulse, leg in zip(IMPULSES, recoveries):
        print(f"J={impulse} N·s  recovery Δv={leg.delta_v:.6f} m/s  final state={leg.x[-1]}")

    figure = plot_scp(asteroid, approach, recoveries, IMPULSES)
    if args.output:
        figure.savefig(args.output, dpi=150)
    else:
        plt.show()
