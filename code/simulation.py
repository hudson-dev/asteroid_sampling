"""Simulate one run: coast to the surface, apply a contact impulse, and coast again."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from model import Asteroid, Contact, state_derivative

MAX_STEP = 1.0  # s; caps the solver step so plotted paths stay smooth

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


def coast(asteroid: Asteroid, state0: np.ndarray, t0: float, t_final: float):
    """Integrate unpowered flight until the spacecraft reaches the surface or t_final.

    Returns the sample times, the states as (N, 4) rows, and whether it reached the surface.
    """
    solution = solve_ivp(
        state_derivative, (t0, t_final), state0, args=(asteroid,), events=altitude, max_step=MAX_STEP,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    reached_surface = solution.status == 1
    return solution.t, solution.y.T, reached_surface


def simulate(asteroid: Asteroid, initial_state, impulse, mass: float, t_final: float) -> Run:
    """Coast from initial_state to the surface, apply the impulse, then coast until t_final."""
    t, states, touched = coast(asteroid, np.asarray(initial_state, float), 0.0, t_final)
    if not touched:
        return Run(t, states, None, "no contact")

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
