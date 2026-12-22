"""Plots of simulated runs and optimized sampling trajectories."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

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


def _shade_safe_set(path, site, height):
    """Shade nᵀ(r − q) ≥ height. Normal velocity is a separate terminal condition."""
    normal = site / np.linalg.norm(site)
    tangent = np.array([-normal[1], normal[0]])
    boundary = site + height * normal
    label = f"Terminal safe set\nHeight ≥ {height:g} m\nNormal velocity ≥ 0"
    region = Polygon(np.zeros((4, 2)), facecolor="#def3e5", edgecolor="#308354",
                     linestyle="-.", linewidth=1.4, label=label, zorder=-1)
    # Keep three edges outside the view, even when zooming or panning. Like
    # the asteroid, the half-plane must not affect the trajectory axis limits.
    path.add_artist(region)

    def resize(ax):
        span = 2 * np.max(np.abs(ax.viewLim.get_points() - boundary))
        a, b = boundary - span * tangent, boundary + span * tangent
        region.set_xy([a, b, b + span * normal, a + span * normal])

    path.callbacks.connect("xlim_changed", resize)
    path.callbacks.connect("ylim_changed", resize)
    resize(path)


def _scp_paths(path, asteroid, paths, impulses, safe_height):
    """Draw the common approach, contact and recovery branches on one set of axes."""
    approach, *recoveries = paths
    path.add_artist(Circle((0, 0), asteroid.radius, facecolor="0.9", edgecolor="0.6", zorder=0))
    path.set(xlabel="x (m)", ylabel="y (m)")
    path.margins(0.12)
    path.grid(alpha=0.22)
    path.set_axisbelow(True)

    lines = path.plot(*approach.T, color="#182632", lw=2.5, label="Approach", zorder=3)
    colors = ["#c24c19", "#007c6d", "#315eb1", "#8744a2"]
    for i, (points, (jx, jy)) in enumerate(zip(recoveries, impulses, strict=True)):
        lines += path.plot(*points.T, color=colors[i % len(colors)], lw=2, label=f"J = ({jx:g}, {jy:g}) N·s",
                           marker="o", markevery=[-1], markersize=5)
    path.plot(*approach[0], "o", color="#182632", ms=6, label="Start", zorder=4)
    path.plot(*approach[-1], "x", color="#182632", ms=8, mew=2, label="Contact", zorder=4)
    if safe_height is not None:
        _shade_safe_set(path, approach[-1], safe_height)
    return lines


def plot_scp(asteroid, approach, recoveries, impulses):
    """Plot the shared SCP approach and the recovery for each impulse."""
    fig, path = plt.subplots(figsize=(10, 6.5), layout="constrained")
    _scp_paths(path, asteroid, [leg.x[:, :2] for leg in [approach, *recoveries]], impulses,
               recoveries[0].safe_height)
    path.set_aspect("equal", adjustable="datalim")
    path.set_title("Trajectories in the asteroid-fixed frame")
    path.legend(loc="upper left")
    return fig


class IterationPlot:
    """Compare consecutive SCP paths on fixed, equally scaled axes."""

    def __init__(self, asteroid, history, impulses):
        self.history = history
        self.figure, path = plt.subplots(figsize=(10, 6.5))
        self.figure.subplots_adjust(left=0.08, right=0.71, bottom=0.10, top=0.95)
        # Keep the readout and legend together, outside the trajectory axes.
        sidebar = 0.74
        self.heading = self.figure.text(sidebar, 0.95, "", va="top", fontsize=13)
        self.detail = self.figure.text(sidebar, 0.89, "", va="top", fontsize=10, linespacing=1.6)
        self.lines = _scp_paths(path, asteroid, history[0].paths, impulses, history[0].safe_height)
        self.previous = []
        for i, line in enumerate(self.lines):
            ghost, = path.plot([], [], "--", color=line.get_color(), lw=1.6, alpha=0.6, zorder=1,
                               marker="o" if i else None, markerfacecolor="none", markevery=[-1])
            self.previous.append(ghost)
        path.plot([], [], "--", color="0.5", label="Previous iterate")
        path.legend(loc="upper left", bbox_to_anchor=(sidebar, 0.74), bbox_transform=self.figure.transFigure,
                    frameon=False, borderaxespad=0, borderpad=0, labelspacing=0.95)
        for frame in history:
            for points in frame.paths:
                path.update_datalim(points)
        path.autoscale_view()
        path.set_autoscale_on(False)
        path.set_aspect("equal")
        self.draw(0)

    def draw(self, index):
        frame = self.history[index]
        for line, points in zip(self.lines, frame.paths, strict=True):
            line.set_data(*points.T)
        for line in self.previous:
            line.set_visible(index > 0)
        self.heading.set_text(f"Iteration {index}/{len(self.history) - 1}")
        if index == 0:
            self.detail.set_text("")
        else:
            shifts = []
            for line, old, new in zip(self.previous, self.history[index - 1].paths, frame.paths, strict=True):
                line.set_data(*old.T)
                shifts.append(np.linalg.norm(new - old, axis=1).max())
            self.detail.set_text(f"Max node shift  {max(shifts):.3g} m\n"
                                 f"Worst-case Δv  {frame.delta_v:.8f} m/s\n"
                                 f"Scaled defect  {frame.defect:.2e}")
        self.figure.canvas.draw_idle()

    def show(self):
        from matplotlib.widgets import Button, Slider

        self.figure.subplots_adjust(bottom=0.22)
        last = len(self.history) - 1
        self.slider = Slider(self.figure.add_axes([0.30, 0.055, 0.60, 0.04]), "Iteration", 0, last,
                             valinit=0, valstep=1, valfmt="%d")
        self.button = Button(self.figure.add_axes([0.075, 0.045, 0.11, 0.06]), "Play")
        self.timer = self.figure.canvas.new_timer(interval=1250)
        self.playing = False
        self.timer.add_callback(self._advance)
        self.slider.on_changed(self._select)
        self.button.on_clicked(lambda event: self._play(not self.playing))
        self.figure.canvas.mpl_connect("close_event", lambda event: self.timer.stop())
        plt.show()

    def _play(self, enabled):
        self.playing = enabled
        if enabled:
            if self.slider.val == self.slider.valmax:
                self.slider.set_val(0)
            self.timer.start()
        else:
            self.timer.stop()
        self.button.label.set_text("Pause" if enabled else "Play")
        self.figure.canvas.draw_idle()

    def _select(self, value):
        if value == self.slider.valmax:
            self._play(False)
        self.draw(int(value))

    def _advance(self):
        if self.playing:
            self.slider.set_val(self.slider.val + 1)

    def save(self, filename):
        """Write one GIF frame per iterate, including the initial guess."""
        from matplotlib.animation import PillowWriter

        writer = PillowWriter(fps=0.8)
        with writer.saving(self.figure, filename, dpi=120):
            for index in range(len(self.history)):
                self.draw(index)
                writer.grab_frame()
