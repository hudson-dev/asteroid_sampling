"""Fixed-step propagation and linearization of free flight between contact events."""

from __future__ import annotations

import numpy as np

from model import Asteroid, state_derivative


def rk4_step(state: np.ndarray, u: np.ndarray, dt: float, asteroid: Asteroid) -> np.ndarray:
    """Advance [x, y, vx, vy] by dt seconds with constant thrust acceleration u in B."""
    state = np.asarray(state, dtype=float)
    # The dynamics are autonomous, so stage times are relative to the start of the step.
    k1 = state_derivative(0.0, state, asteroid, u)
    k2 = state_derivative(dt / 2, state + dt * k1 / 2, asteroid, u)
    k3 = state_derivative(dt / 2, state + dt * k2 / 2, asteroid, u)
    k4 = state_derivative(dt, state + dt * k3, asteroid, u)
    return state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def discrete_jacobians(
    state: np.ndarray, u: np.ndarray, dt: float, asteroid: Asteroid,
) -> tuple[np.ndarray, np.ndarray]:
    """Return A = ∂x_next/∂x (4×4) and B = ∂x_next/∂u (4×2) for one RK4 step."""
    z = np.concatenate([state, u], dtype=float)
    # Balance roundoff and second-order truncation error for centered differences.
    steps = np.cbrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(z))
    jacobian = np.empty((4, 6))
    for j, h in enumerate(steps):
        plus, minus = z.copy(), z.copy()
        plus[j] += h
        minus[j] -= h
        forward = rk4_step(plus[:4], plus[4:], dt, asteroid)
        backward = rk4_step(minus[:4], minus[4:], dt, asteroid)
        jacobian[:, j] = (forward - backward) / (plus[j] - minus[j])
    return jacobian[:, :4], jacobian[:, 4:]


def euler_matrices(r: np.ndarray, dt: float, asteroid: Asteroid):
    """A, B, z for x[k+1] ≈ A x[k] + B u[k] + z, linearized at position r."""
    omega = np.array([[0.0, -asteroid.spin], [asteroid.spin, 0.0]])
    eye = np.eye(2)
    distance = np.linalg.norm(r)
    G = asteroid.mu / distance**3 * (3 * np.outer(r, r) / distance**2 - eye)
    A = np.block([[np.zeros((2, 2)), eye], [G - omega @ omega, -2 * omega]])
    B = np.vstack([np.zeros((2, 2)), eye])
    z = np.concatenate([np.zeros(2), -3 * asteroid.mu * r / distance**3])
    return np.eye(4) + dt * A, dt * B, dt * z
