import unittest

import numpy as np

from asteroid_sampling import parse_args
from model import Asteroid, Contact, acceleration, state_derivative
from simulation import simulate

ASTEROID = Asteroid(radius=250.0, mu=5.0, spin=4.0e-4)
MASS = 100.0
START = (0.0, 252.0, 0.0, -0.02)


def jacobi_constant(run, asteroid):
    """½‖v‖² - ½ω²‖r‖² - μ/‖r‖, which unpowered flight in the rotating frame conserves."""
    distance = np.linalg.norm(run.r, axis=1)
    return (0.5 * np.sum(run.v**2, axis=1) - 0.5 * asteroid.spin**2 * distance**2
            - asteroid.mu / distance)


class DynamicsTests(unittest.TestCase):
    def test_thrust_changes_only_velocity_derivative(self):
        state = np.array(START)
        u = np.array([1e-4, -2e-4])
        coast = state_derivative(0.0, state, ASTEROID)
        powered = state_derivative(0.0, state, ASTEROID, u)
        np.testing.assert_array_equal(powered[:2], state[2:])
        np.testing.assert_allclose(powered - coast, [0.0, 0.0, *u])

    def test_planar_acceleration_matches_vector_form(self):
        r, v, u = np.array([30.0, 240.0]), np.array([0.01, -0.02]), np.array([1e-4, -2e-4])
        omega = np.array([0.0, 0.0, ASTEROID.spin])
        r3, v3, u3 = (np.append(a, 0.0) for a in (r, v, u))
        expected = (-ASTEROID.mu * r3 / np.linalg.norm(r3)**3 + u3
                    - 2 * np.cross(omega, v3) - np.cross(omega, np.cross(omega, r3)))
        np.testing.assert_allclose(acceleration(r, v, ASTEROID, u), expected[:2], rtol=1e-12)

    def test_unpowered_flight_conserves_jacobi_constant(self):
        run = simulate(ASTEROID, (5.0, 252.0, 0.01, -0.02), (0.0, 0.0), MASS, t_final=1000)
        jacobi = jacobi_constant(run, ASTEROID)
        np.testing.assert_allclose(jacobi, jacobi[0], rtol=0, atol=1e-12)

    def test_radial_fall_without_spin_matches_energy(self):
        asteroid = Asteroid(radius=250.0, mu=5.0, spin=0.0)
        run = simulate(asteroid, START, (0.0, 0.0), MASS, t_final=1000)
        y0, vy0 = START[1], START[3]
        expected_speed = np.sqrt(vy0**2 + 2 * asteroid.mu * (1 / asteroid.radius - 1 / y0))
        self.assertAlmostEqual(run.contact.inward_speed, expected_speed, places=12)


class ContactTests(unittest.TestCase):
    def test_contact_keeps_position_and_adds_impulse_over_mass(self):
        impulse = np.array([2.0, 4.0])
        run = simulate(ASTEROID, START, impulse, MASS, t_final=1000)
        contact = run.contact
        self.assertAlmostEqual(np.linalg.norm(contact.site), ASTEROID.radius)
        before, after = run.state[run.t == contact.time]
        np.testing.assert_array_equal(before[:2], after[:2])
        np.testing.assert_allclose(after[2:] - before[2:], impulse / MASS)

    def test_inward_and_tangential_velocity(self):
        contact = Contact(time=0.0, site=np.array([0.0, 250.0]), velocity_before=np.array([0.01, -0.03]),
                          impulse=np.zeros(2), mass=MASS)
        self.assertAlmostEqual(contact.inward_speed, 0.03)
        np.testing.assert_allclose(contact.tangential_velocity, [0.01, 0.0])

    def test_outcomes(self):
        cases = [
            ("no contact", (0.0, 252.0, 0.0, 0.5), (0.0, 4.0), 1000),
            ("no separation", START, (0.0, 2.0), 1000),
            ("second contact", START, (0.0, 4.0), 1000),
            ("in flight", START, (0.0, 4.0), 200),
        ]
        for outcome, initial_state, impulse, t_final in cases:
            with self.subTest(outcome=outcome):
                run = simulate(ASTEROID, initial_state, impulse, MASS, t_final)
                self.assertEqual(run.outcome, outcome)
                self.assertTrue(np.all(np.linalg.norm(run.r, axis=1) >= ASTEROID.radius - 1e-9))
                self.assertTrue(np.all(np.diff(run.t) >= 0))

    def test_slow_departures_come_back_to_the_surface(self):
        for x in np.linspace(-20, 20, 11):
            start = (x, 252.0, 0.0, -0.02)
            approach = simulate(ASTEROID, start, (0.0, 0.0), MASS, t_final=1000).contact
            for speed in (1e-7, 1e-6, 1e-5, 1e-4):
                with self.subTest(x=x, speed=speed):
                    impulse = MASS * (approach.inward_speed + speed) * approach.normal
                    run = simulate(ASTEROID, start, impulse, MASS, t_final=1000)
                    self.assertEqual(run.outcome, "second contact")
                    self.assertGreaterEqual(np.linalg.norm(run.r, axis=1).min(), ASTEROID.radius - 1e-9)
                    # The approach's tangential speed barely changes the hop time 2 v / g.
                    r, v = run.contact.site, run.contact.velocity_after
                    fall = -(run.contact.normal @ acceleration(r, v, ASTEROID)) - v @ v / ASTEROID.radius
                    hop_time = run.t[-1] - run.contact.time
                    np.testing.assert_allclose(hop_time, 2 * speed / fall, rtol=0.02)

    def test_start_on_surface_allows_roundoff(self):
        r = np.array([0.0, ASTEROID.radius - 3e-14])
        run = simulate(ASTEROID, (*r, 0.0, 1e-6), (0.0, 0.0), MASS, t_final=1000)
        self.assertIsNotNone(run.contact)

    def test_invalid_inputs_are_rejected(self):
        cases = [
            ("below the surface", (0.0, 240.0, 0.0, -0.02), MASS, 1000),
            ("mass", START, 0.0, 1000),
            ("mass", START, -MASS, 1000),
            ("t_final", START, MASS, -100),
        ]
        for message, initial_state, mass, t_final in cases:
            with self.subTest(message=message, mass=mass), self.assertRaisesRegex(ValueError, message):
                simulate(ASTEROID, initial_state, (0.0, 4.0), mass, t_final)


class CommandLineTests(unittest.TestCase):
    def test_negative_scientific_notation(self):
        args = parse_args(["--spin", "-4e-4", "--initial", "-1e1", "252", "-1e-2", "-.02", "--impulse", "-1e0", "4"])
        self.assertEqual(args.spin, -4e-4)
        self.assertEqual(args.initial, [-10.0, 252.0, -0.01, -0.02])
        self.assertEqual(args.impulse, [[-1.0, 4.0]])


if __name__ == "__main__":
    unittest.main()
