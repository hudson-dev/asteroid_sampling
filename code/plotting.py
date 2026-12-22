"""Overlay several simulated runs on one figure."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from model import Asteroid
from simulation import Run


class OverlayPlot:
    """Path in the asteroid-fixed frame, altitude, and radial velocity, one color per run."""

    def __init__(self, asteroid: Asteroid):
        self.radius = asteroid.radius
        self.figure = plt.figure(figsize=(12, 6), layout="constrained")
        axes = self.figure.subplot_mosaic([["path", "altitude"], ["path", "radial"]])
        self.path, self.altitude, self.radial = axes["path"], axes["altitude"], axes["radial"]
        self.radial.sharex(self.altitude)

        # add_artist, unlike add_patch, doesn't zoom the view out to the whole asteroid.
        self.path.add_artist(Circle((0, 0), self.radius, facecolor="0.88", edgecolor="0.45", zorder=0))
        self.path.set_aspect("equal", adjustable="datalim")
        self.path.margins(0.15)
        self.path.set(title="Path in asteroid-fixed frame (red start, green end, x contact)", xlabel="x (m)",
                      ylabel="y (m)")
        self.altitude.set(title="Altitude above surface", ylabel="Altitude (m)")
        self.radial.set(title="Radial velocity (positive = moving away)", xlabel="Time (s)",
                        ylabel="Radial velocity (m/s)")
        for ax in (self.altitude, self.radial):
            ax.axhline(0, color="0.45", linewidth=0.8)
        for ax in axes.values():
            ax.grid(alpha=0.3)

    def add(self, run: Run, label: str) -> None:
        distance = np.linalg.norm(run.r, axis=1)
        radial_velocity = np.sum(run.r * run.v, axis=1) / distance

        (line,) = self.path.plot(*run.r.T, label=f"{label}: {run.outcome}")
        color = line.get_color()
        self.path.plot(*run.r[0], "o", color="red")
        self.path.plot(*run.r[-1], "o", color="green")
        self.altitude.plot(run.t, distance - self.radius, color=color)
        self.radial.plot(run.t, radial_velocity, color=color)
        if run.contact is not None:
            self.path.plot(*run.contact.site, "x", color=color, markersize=9)
            self.altitude.plot(run.contact.time, 0, "x", color=color, markersize=9)
            # Runs share the same approach, so mark each post-contact velocity explicitly.
            self.radial.plot(run.contact.time, run.contact.outward_speed_after, "o", color=color)
        self.path.legend(fontsize="small")

    def show(self) -> None:
        plt.show()

    def save(self, path: str) -> None:
        self.figure.savefig(path, dpi=150)


def plot_scp(asteroid, approach, recoveries, impulses):
    """Plot the shared SCP approach and the recovery for each impulse."""
    fig, path = plt.subplots(figsize=(10, 6.5), layout="constrained")
    path.add_artist(Circle((0, 0), asteroid.radius, facecolor="0.9", edgecolor="0.6", zorder=0))
    path.set_aspect("equal", adjustable="datalim")
    path.set(title="Trajectories in the asteroid-fixed frame", xlabel="x (m)", ylabel="y (m)")
    path.margins(0.12)
    path.grid(alpha=0.22)
    path.set_axisbelow(True)

    path.plot(*approach.x[:, :2].T, color="#182632", lw=2.5, label="Approach", zorder=3)
    colors = ["#c24c19", "#007c6d", "#315eb1", "#8744a2"]
    for i, (leg, (jx, jy)) in enumerate(zip(recoveries, impulses, strict=True)):
        path.plot(*leg.x[:, :2].T, color=colors[i % len(colors)], lw=2, label=f"J = ({jx:g}, {jy:g}) N·s")
    path.plot(*approach.x[0, :2], "o", color="#182632", ms=6, label="Start", zorder=4)
    path.plot(*approach.x[-1, :2], "x", color="#182632", ms=8, mew=2, label="Contact", zorder=4)
    path.legend(loc="upper left")
    return fig
