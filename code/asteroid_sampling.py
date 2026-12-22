"""Simulate a spacecraft approaching a planar asteroid, touching it, and leaving with
different contact impulses, then overlay the runs on one plot.

Run from this folder in the asteroid-sampling Conda environment:
    conda activate asteroid-sampling
    python asteroid_sampling.py                               # default impulses
    python asteroid_sampling.py --impulse 0 4 --impulse 1 4   # compare your own impulses
    python asteroid_sampling.py --spin 0 --output runs.png    # no spin; save instead of showing
"""

from __future__ import annotations

import argparse
import sys

from model import Asteroid
from simulation import Run, simulate

# parameters
RADIUS = 250.0          # m
MU = 5.0                # m³/s²
SPIN = 4.0e-4           # rad/s
SPACECRAFT_MASS = 100.0  # kg
INITIAL_STATE = (0.0, 252.0, 0.0, -0.02)  # x, y (m), vx, vy (m/s): 2 m above the surface, descending
IMPULSES = [(0.0, 2.0), (0.0, 4.0), (2.0, 4.0), (0.0, 5.0)]  # (Jx, Jy) in asteroid-fixed axes, N·s
T_FINAL = 1000.0        # s


def is_negative_number(arg: str) -> bool:
    try:
        float(arg)
    except ValueError:
        return False
    return arg.startswith("-")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options. For example,

        python asteroid_sampling.py --initial 0 252 -0.01 -0.02 --impulse 0 4 --impulse -1 4

    gives initial=[0.0, 252.0, -0.01, -0.02], impulse=[[0.0, 4.0], [-1.0, 4.0]], and the
    defaults spin=0.0004, mass=100.0, t_final=1000.0, output=None.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--initial", type=float, nargs=4, default=INITIAL_STATE, metavar=("X", "Y", "VX", "VY"),
                        help="initial position (m) and velocity (m/s) in the asteroid-fixed frame")
    parser.add_argument("--impulse", type=float, nargs=2, action="append", metavar=("JX", "JY"),
                        help="contact impulse in asteroid-fixed axes (N·s); repeat to overlay runs")
    parser.add_argument("--spin", type=float, default=SPIN, help="asteroid spin rate (rad/s)")
    parser.add_argument("--mass", type=float, default=SPACECRAFT_MASS, help="spacecraft mass (kg)")
    parser.add_argument("--t-final", type=float, default=T_FINAL, help="end time of every run (s)")
    parser.add_argument("--output", help="save the figure to this file instead of opening a window")
    # argparse mistakes values like -4e-4 for options; a leading space marks them as values.
    argv = sys.argv[1:] if argv is None else argv
    return parser.parse_args([f" {arg}" if is_negative_number(arg) else arg for arg in argv])


def summarize(label: str, run: Run) -> str:
    if run.contact is None:
        return f"{label}: {run.outcome}"
    contact = run.contact
    return (f"{label}: contact at {contact.time:.1f} s, normal velocity "
            f"{-contact.inward_speed:+.4f} → {contact.outward_speed_after:+.4f} m/s, "
            f"{run.outcome} at {run.t[-1]:.1f} s")


def main() -> None:
    from plotting import OverlayPlot

    args = parse_args()
    asteroid = Asteroid(radius=RADIUS, mu=MU, spin=args.spin)
    plot = OverlayPlot(asteroid)
    for impulse in args.impulse or IMPULSES:
        run = simulate(asteroid, args.initial, impulse, args.mass, args.t_final)
        label = f"J = ({impulse[0]:g}, {impulse[1]:g}) N·s"
        print(summarize(label, run))
        plot.add(run, label)

    if args.output:
        plot.save(args.output)
    else:
        plot.show()


if __name__ == "__main__":
    main()
