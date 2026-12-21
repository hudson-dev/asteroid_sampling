"""Planar spacecraft dynamics near an asteroid, written in the asteroid-fixed frame B.

B rotates with the asteroid at a constant rate ω about z. The spacecraft state is
x = [r, v], where r is position and v is velocity measured relative to B.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Asteroid:
    radius: float  # m; the surface is a circle centered on the origin
    mu: float      # gravitational parameter, m³/s²
    spin: float    # ω, rad/s, counterclockwise about z


def spin_cross(omega: float, a: np.ndarray) -> np.ndarray:
    """ω x a for ω = ω ẑ and a planar vector a, returned as its planar (x, y) part."""
    return np.cross([0.0, 0.0, omega], np.append(a, 0.0))[:2]


def gravity(r: np.ndarray, mu: float) -> np.ndarray:
    """g(r) = -μ r / ‖r‖³."""
    return -mu * r / np.linalg.norm(r) ** 3


def acceleration(r: np.ndarray, v: np.ndarray, asteroid: Asteroid, u=(0.0, 0.0)) -> np.ndarray:
    """v̇ = g(r) + u - 2 ω x v - ω x (ω x r)."""
    coriolis = -2 * spin_cross(asteroid.spin, v)
    centrifugal = -spin_cross(asteroid.spin, spin_cross(asteroid.spin, r))
    return gravity(r, asteroid.mu) + np.asarray(u) + coriolis + centrifugal


def state_derivative(t: float, state: np.ndarray, asteroid: Asteroid, u=(0.0, 0.0)) -> np.ndarray:
    """ẋ = [v, v̇] with thrust acceleration u in asteroid-fixed axes (m/s²)."""
    r, v = state[:2], state[2:]
    return np.concatenate([v, acceleration(r, v, asteroid, u)])


@dataclass(frozen=True)
class Contact:
    """Instantaneous touchdown at t_c: position is unchanged and velocity jumps by J/m."""

    time: float                  # t_c, s
    site: np.ndarray             # q = r(t_c⁻), m
    velocity_before: np.ndarray  # v(t_c⁻), m/s
    impulse: np.ndarray          # J, delivered by the surface, in B axes, N·s
    mass: float                  # m, kg

    @property
    def velocity_after(self) -> np.ndarray:
        """v(t_c⁺) = v(t_c⁻) + J / m."""
        return self.velocity_before + self.impulse / self.mass

    @property
    def normal(self) -> np.ndarray:
        """n, the outward normal of the circular surface at the contact site."""
        return self.site / np.linalg.norm(self.site)

    @property
    def inward_speed(self) -> float:
        """c_n = -nᵀ v(t_c⁻)."""
        return -self.normal @ self.velocity_before

    @property
    def tangential_velocity(self) -> np.ndarray:
        """v_t = v(t_c⁻) - (nᵀ v(t_c⁻)) n."""
        return self.velocity_before + self.inward_speed * self.normal

    @property
    def outward_speed_after(self) -> float:
        """nᵀ v(t_c⁺); positive means the spacecraft leaves the surface."""
        return self.normal @ self.velocity_after
