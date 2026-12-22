"""Simulate one run: coast to the surface, apply a contact impulse, and coast again."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from model import Asteroid, Contact, acceleration, state_derivative

MAX_STEP = 1.0  # s; caps the solver step so plotted paths stay smooth
SURFACE_TOLERANCE = 1e-9  # m; a start this far below the surface counts as roundoff


@dataclass(frozen=True)
class Run:
    """The spacecraft's history from t = 0 to the end of the run.

    Possible outcomes:
        "no contact"      never reached the surface before t_final
        "no separation"   the impulse left the spacecraft moving into the surface
        "second contact"  left the surface and came back down before t_final
        "in flight"       left the surface and was still flying at t_final
    """

    t: np.ndarray      # (N,) s; t_c appears twice, just before and just after contact
    state: np.ndarray  # (N, 4) rows of [x, y, vx, vy] in frame B
    contact: Contact | None
    outcome: str

    @property
    def r(self) -> np.ndarray:
        return self.state[:, :2]

    @property
    def v(self) -> np.ndarray:
        return self.state[:, 2:]


def altitude(t: float, state: np.ndarray, asteroid: Asteroid) -> float:
    return np.linalg.norm(state[:2]) - asteroid.radius


altitude.terminal = True   # stop integrating at the surface
altitude.direction = -1    # but only when descending through it


def on_surface(r: np.ndarray, radius: float) -> np.ndarray:
    """Project r onto the surface, rounding outward so that its altitude is never negative.

    The altitude event only fires when descending from altitude >= 0, so a coast that starts
    even one roundoff error below the surface could miss its next contact.
    """
    return r * (radius / np.linalg.norm(r)) * (1 + 8 * np.finfo(float).eps)


def launch_step(asteroid: Asteroid, state0: np.ndarray) -> float | None:
    """First solver step for a slow ascent, or None to let the solver choose.

    Events are only checked at the ends of a step, so a hop that fits inside the first step
    would go unseen. Stopping near the top of the hop puts its descent in a later step.
    """
    r, v = state0[:2], state0[2:]
    distance = np.linalg.norm(r)
    climb_rate = r @ v / distance
    # d²‖r‖/dt², including the curvature term from tangential motion.
    climb_acceleration = (r @ acceleration(r, v, asteroid) + v @ v - climb_rate**2) / distance
    if climb_rate > 0 and climb_rate < -climb_acceleration * MAX_STEP:
        return climb_rate / -climb_acceleration
    return None


def coast(asteroid: Asteroid, state0: np.ndarray, t0: float, t_final: float):
    """Integrate unpowered flight until the spacecraft reaches the surface or t_final.

    Returns the sample times, the states as (N, 4) rows, and whether it reached the surface.
    """
    first_step = launch_step(asteroid, state0)
    if first_step is not None and first_step >= t_final - t0:
        first_step = None  # the run ends before the top of the hop
    solution = solve_ivp(
        state_derivative, (t0, t_final), state0, args=(asteroid,), events=altitude,
        max_step=MAX_STEP, first_step=first_step,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    reached_surface = solution.status == 1
    return solution.t, solution.y.T, reached_surface


def simulate(asteroid: Asteroid, initial_state, impulse, mass: float, t_final: float) -> Run:
    """Coast from initial_state to the surface, apply the impulse, then coast until t_final."""
    if not mass > 0:
        raise ValueError(f"mass must be positive, got {mass}")
    if not t_final > 0:
        raise ValueError(f"t_final must be positive, got {t_final}")
    state0 = np.array(initial_state, float)
    start_altitude = altitude(0.0, state0, asteroid)
    if not start_altitude >= -SURFACE_TOLERANCE:
        raise ValueError(f"initial position is below the surface (altitude {start_altitude:g} m)")
    if start_altitude < 0:
        state0[:2] = on_surface(state0[:2], asteroid.radius)

    t, states, touched = coast(asteroid, state0, 0.0, t_final)
    if not touched:
        return Run(t, states, None, "no contact")

    states[-1, :2] = on_surface(states[-1, :2], asteroid.radius)
    contact = Contact(
        time=t[-1], site=states[-1, :2], velocity_before=states[-1, 2:],
        impulse=np.asarray(impulse, float), mass=mass,
    )
    after = np.concatenate([contact.site, contact.velocity_after])
    if contact.outward_speed_after <= 0:
        # Coasting from here would pass through the surface, so the run ends at contact.
        return Run(np.append(t, contact.time), np.vstack([states, after]), contact, "no separation")

    t_after, states_after, touched_again = coast(asteroid, after, contact.time, t_final)
    outcome = "second contact" if touched_again else "in flight"
    return Run(np.concatenate([t, t_after]), np.vstack([states, states_after]), contact, outcome)
