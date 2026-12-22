import unittest

import numpy as np

from asteroid_sampling import INITIAL_STATE, IMPULSES, MU, RADIUS, SPACECRAFT_MASS, SPIN
from discretization import euler_matrices
from model import Asteroid, state_derivative
from scp import Leg, rk4_rollout, solve_scp

ASTEROID = Asteroid(RADIUS, MU, SPIN)


class ScpTests(unittest.TestCase):
    def test_rollout_carries_error_through_scheduled_impulse(self):
        # With no gravity or spin the exact motion is piecewise parabolic.
        approach = Leg(np.zeros((3, 4)), np.array([[0, 1], [0, -1]]), 2.0)
        approach.x[0] = [0, 255, 0, -2]
        recovery = Leg(np.zeros((2, 4)), np.array([[0, 2]]), 1.0)
        inbound, outbound = rk4_rollout(
            Asteroid(RADIUS, 0, 0), approach, [recovery, recovery], [(0, 6), (2, 8)], 2.0,
        )
        np.testing.assert_allclose(inbound[-1], [0, 251, 0, -2])
        np.testing.assert_allclose(outbound[0], [[0, 251, 0, 1], [0, 253, 0, 3]])
        np.testing.assert_allclose(outbound[1], [[0, 251, 1, 2], [1, 254, 1, 4]])

    def test_euler_linearization(self):
        x = np.array([100.0, 240.0, 0.01, -0.02])
        u = np.array([1e-4, -2e-4])
        dt = 5.0
        A, B, z = euler_matrices(x[:2], dt, ASTEROID)

        def step(state, control):
            return state + dt * state_derivative(0, state, ASTEROID, control)

        np.testing.assert_allclose(A @ x + B @ u + z, step(x, u), atol=1e-14, rtol=0)
        dx = np.array([0.01, -0.02, 1e-4, 2e-4])
        du = np.array([1e-5, 0.0])
        difference = (step(x + dx, u + du) - step(x - dx, u - du)) / 2
        np.testing.assert_allclose(A @ dx + B @ du, difference, atol=1e-13, rtol=0)

    def test_shared_approach_and_all_recoveries(self):
        approach, recoveries = solve_scp()
        self.assertEqual(len(recoveries), len(IMPULSES))
        np.testing.assert_allclose(approach.x[0], INITIAL_STATE, atol=1e-9)
        before = approach.x[-1]
        np.testing.assert_allclose(before[:2], [0, RADIUS], atol=1e-9, rtol=0)
        self.assertTrue(0.01 - 1e-9 <= -before[3] <= 0.018 + 1e-9)
        self.assertLessEqual(abs(before[2]), 0.005 + 1e-9)
        for leg, impulse in zip(recoveries, IMPULSES):
            jump = np.r_[0, 0, np.array(impulse) / SPACECRAFT_MASS]
            np.testing.assert_allclose(leg.x[0] - before, jump, atol=1e-9)
            self.assertGreaterEqual(leg.x[-1, 1], RADIUS + 5 - 1e-8)
            self.assertGreaterEqual(leg.x[-1, 3], -1e-9)
        for leg in [approach, *recoveries]:
            self.assertGreaterEqual(np.linalg.norm(leg.x[:, :2], axis=1).min(), RADIUS - 1e-8)
            self.assertLessEqual(np.linalg.norm(leg.u, axis=1).max(), 5e-4 + 1e-9)
            for x, u, next_x in zip(leg.x, leg.u, leg.x[1:]):
                expected = x + leg.dt * state_derivative(0, x, ASTEROID, u)
                np.testing.assert_allclose(next_x[:2], expected[:2], rtol=0, atol=3e-6)
                np.testing.assert_allclose(next_x[2:], expected[2:], rtol=0, atol=5e-9)

    def test_worst_case_effort_without_gravity_or_spin(self):
        # The weakest impulse gives 0.01 m/s outward. To reach 1.5 m in two
        # 50 s Euler steps, the first step must add at least 0.01 m/s.
        approach, recoveries = solve_scp(
            Asteroid(RADIUS, 0, 0), n_approach=3, n_recovery=3, t_final=200,
            c_min=0.02, c_max=0.02, safe_height=1.5, impulses=[(0, 3), (0, 3.2)],
        )
        cost = approach.delta_v + max(leg.delta_v for leg in recoveries)
        self.assertAlmostEqual(cost, 0.01, places=7)

    def test_virtual_control_cannot_hide_failed_separation(self):
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            solve_scp(impulses=[(0, 0)], n_approach=11, n_recovery=21, max_iter=4)


if __name__ == "__main__":
    unittest.main()
