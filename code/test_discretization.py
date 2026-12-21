import unittest

import numpy as np
from scipy.integrate import solve_ivp

from discretization import discrete_jacobians, rk4_step
from model import Asteroid, state_derivative

ASTEROID = Asteroid(radius=250.0, mu=5.0, spin=4.0e-4)
STATE = np.array([100.0, 240.0, 0.01, -0.02])
THRUST = np.array([1e-4, -2e-4])


def reference_step(state, u, dt):
    solution = solve_ivp(
        state_derivative, (0.0, dt), state, args=(ASTEROID, u),
        method="DOP853", rtol=1e-13, atol=1e-15,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y[:, -1]


class DiscretizationTests(unittest.TestCase):
    def test_constant_acceleration_solution_and_jacobians(self):
        asteroid = Asteroid(radius=250.0, mu=0.0, spin=0.0)
        dt = 5.0
        eye = np.eye(2)
        expected_A = np.block([[eye, dt * eye], [np.zeros((2, 2)), eye]])
        expected_B = np.vstack([0.5 * dt**2 * eye, dt * eye])
        expected_state = expected_A @ STATE + expected_B @ THRUST
        np.testing.assert_allclose(rk4_step(STATE, THRUST, dt, asteroid), expected_state, rtol=1e-13)
        A, B = discrete_jacobians(STATE, THRUST, dt, asteroid)
        np.testing.assert_allclose(A, expected_A, rtol=0, atol=5e-9)
        np.testing.assert_allclose(B, expected_B, rtol=0, atol=5e-9)

    def test_rk4_fourth_order_convergence(self):
        duration = 200.0
        expected = reference_step(STATE, THRUST, duration)
        errors = []
        for count in (4, 8):
            state = STATE.copy()
            for _ in range(count):
                state = rk4_step(state, THRUST, duration / count, ASTEROID)
            errors.append(np.linalg.norm(state - expected))
        # Halving the step should reduce the global error by about 2⁴.
        self.assertAlmostEqual(errors[0] / errors[1], 16.0, delta=2.0)

    def test_jacobians_against_independent_integrator(self):
        dt = 10.0
        A, B = discrete_jacobians(STATE, THRUST, dt, ASTEROID)
        # Use different perturbations for position (m), velocity (m/s) and thrust (m/s²).
        for j, h in enumerate([1e-2, 1e-2, 1e-4, 1e-4, 1e-5, 1e-5]):
            with self.subTest(column=j):
                delta = np.zeros(6)
                delta[j] = h
                dx, du = delta[:4], delta[4:]
                plus = reference_step(STATE + dx, THRUST + du, dt)
                minus = reference_step(STATE - dx, THRUST - du, dt)
                expected = (plus - minus) / (2 * h)
                column = A[:, j] if j < 4 else B[:, j - 4]
                np.testing.assert_allclose(column, expected, rtol=1e-6, atol=2e-10)


if __name__ == "__main__":
    unittest.main()
