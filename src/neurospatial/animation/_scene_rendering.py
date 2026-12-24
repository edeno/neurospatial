"""Display-independent complete-scene Matplotlib rendering and video writing.

The renderer creates its figure, axes and artists once and afterwards only
updates their data, so a frame costs drawing rather than figure construction.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
from matplotlib.colors import to_rgba

from neurospatial._stacklevel import _external_stacklevel
from neurospatial.animation._prepared import EventWindow, PreparedScene, TrackWindow
from neurospatial.animation._style import (
    _POINT_REGION_SIZE,
    _head_direction_color,
    _marker_area,
    _points,
    _rate_opacity,
    _video_below,
)
from neurospatial.animation._tracks import track_position
from neurospatial.environment import _track_extents

Update = Callable[[float], None]


def _planar(points: np.ndarray) -> np.ndarray:
    """Display coordinates: a native 1-D position is drawn at y = 0.

    A 1-D field has physical position on x and field amplitude on y.
    """
    if points.shape[-1] > 1:
        return points
    return np.concatenate([points, np.zeros_like(points)], axis=-1)


def _scatter(ax: Any, **style: Any) -> Any:
    """An empty marker collection, filled per frame by :func:`_set_points`.

    In 3-D, markers keep their color at any depth (no depth shading).
    """
    if ax.name == "3d":
        style.setdefault("depthshade", False)
    return ax.scatter(*np.empty((3 if ax.name == "3d" else 2, 0)), **style)


def _set_points(collection: Any, points: np.ndarray) -> None:
    """Show the finite rows of ``points``, ``(n, n_dims)`` environment coordinates.

    A missing (NaN) point draws no marker.
    """
    points = _planar(points[np.isfinite(points).all(axis=1)])
    collection.set_visible(len(points) > 0)
    collection.set_offsets(points[:, :2])
    if points.shape[1] == 3:
        collection.set_3d_properties(points[:, 2], "z")


class _Segments:
    """Line segments that draw exactly like one ``ax.plot`` call per segment.

    Planar axes hold one line collection with ``Line2D``'s cap and join
    styles. 3-D axes keep a fixed pool of lines: a collection there would join
    the depth sort that ``Line3D`` stays outside of.
    """

    def __init__(
        self,
        ax: Any,
        count: int,
        *,
        color: Any,
        alpha: float | None = None,
        linewidth: float | None = None,
        zorder: float,
    ) -> None:
        from matplotlib import rcParams
        from matplotlib.collections import LineCollection

        self.lines: list[Any] = []
        self.collection: Any = None
        if ax.name == "3d":
            for _ in range(count):
                (line,) = ax.plot(
                    [],
                    [],
                    [],
                    color=color,
                    alpha=alpha,
                    linewidth=linewidth,
                    zorder=zorder,
                )
                self.lines.append(line)
            return
        self.collection = LineCollection(
            [],
            colors=color,
            alpha=alpha,
            linewidths=rcParams["lines.linewidth"] if linewidth is None else linewidth,
            capstyle=rcParams["lines.solid_capstyle"],
            joinstyle=rcParams["lines.solid_joinstyle"],
            zorder=zorder,
        )
        ax.add_collection(self.collection, autolim=False)

    def set(
        self,
        segments: list[np.ndarray] | np.ndarray,
        *,
        alpha: float | np.ndarray | None = None,
    ) -> None:
        """Draw ``segments``, each ``(2, n_dims)`` in environment coordinates.

        ``alpha`` is one opacity, or one per segment.
        """
        if self.collection is not None:
            self.collection.set_segments([_planar(s) for s in segments])
            if alpha is not None and len(segments):
                self.collection.set_alpha(alpha)
            return
        alphas = np.broadcast_to(np.nan if alpha is None else alpha, len(segments))
        for index, line in enumerate(self.lines):
            line.set_visible(index < len(segments))
            if index < len(segments):
                line.set_data_3d(*segments[index].T)
                if alpha is not None:
                    line.set_alpha(float(alphas[index]))


def _widened(limits: tuple[float, float], span: np.ndarray) -> tuple[float, float]:
    """Axis ``limits`` widened to cover ``span`` (low, high), orientation kept."""
    low, high = sorted(limits)
    low, high = min(low, float(span[0])), max(high, float(span[1]))
    return (low, high) if limits[0] <= limits[1] else (high, low)


def _fit_view(ax: Any, points: np.ndarray) -> None:
    """Autoscale to ``points`` alone, as Matplotlib fits a new Axes, then lock.

    Persistent axes remember earlier frames' data limits and view, so both
    are reset: an unmodified (0, 1) view is how Matplotlib recognizes axes
    that have no data limits yet.
    """
    from matplotlib.transforms import Bbox

    ax.dataLim.set_points(Bbox.null().get_points())
    ax.ignore_existing_data_limits = True
    ax.update_datalim(points)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_autoscale_on(True)
    ax.autoscale_view()
    ax.set_autoscale_on(False)


class SceneRenderer:
    """A reusable Agg canvas; video readers belong to the parent scene."""

    def __init__(
        self, scene: Any, *, dpi: int = 100, figsize: tuple[float, float] | None = None
    ) -> None:
        # Resolve capabilities and shared interpretation before allocating a canvas.
        self.prepared = PreparedScene(scene)
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self.scene = scene
        self.settings = (dpi, figsize)
        width = max(6, 5 * len(scene.fields))
        self.figure = Figure(
            figsize=figsize or (width, 5 + 1.5 * self.prepared.panel_count), dpi=dpi
        )
        self._subplotpars = copy.copy(self.figure.subplotpars)
        self.canvas = FigureCanvasAgg(self.figure)
        # Built on the first render; each entry updates its artists to a time.
        self._updates: list[Update] = []
        # A track's field is drawn along it (``Environment.plot_field``), so
        # the spatial overlays on it are drawn at their distance along it.
        self._along_track = bool(scene.env.is_linearized_track)

    def _shown(self, points: np.ndarray) -> np.ndarray:
        """Display coordinates of environment ``points``, shape ``(..., n_dims)``.

        On a linearized track, the distance along the track, shape
        ``(..., 1)``: the field panel's x axis. Elsewhere ``points`` itself.
        NaN stays NaN.
        """
        if not self._along_track:
            return points
        points = np.asarray(points, dtype=np.float64)
        flat = points.reshape(-1, points.shape[-1])
        along = track_position(self.scene.env, flat) if len(flat) else np.empty(0)
        return along.reshape((*points.shape[:-1], 1))

    def close(self) -> None:
        self.figure.clear()
        self._updates = []

    def render(
        self, time: float, event_window: EventWindow | None = None
    ) -> np.ndarray:
        """The scene at ``time``, as RGB pixels.

        ``event_window`` is the recording time a frame of a sequence stands
        for (:attr:`PreparedScene.event_window`).
        """
        if not np.isfinite(time):
            msg = "time must be finite seconds."
            raise ValueError(msg)
        if not self._updates:
            self._build()
        self.prepared.event_window = event_window
        for update in self._updates:
            update(time)
        self.canvas.draw()  # type: ignore[no-untyped-call]
        return cast("np.ndarray", np.asarray(self.canvas.buffer_rgba())[..., :3].copy())  # type: ignore[no-untyped-call]

    def _build(self) -> None:
        """Create every axis and artist once, laid out at the scene's start.

        One layout for every frame keeps the panels still during playback and
        makes a frame independent of which time was rendered first.
        """
        scene, prepared = self.scene, self.prepared
        start = float(scene.frame_times[0])
        self.figure.clear()
        self.figure.subplotpars = copy.copy(self._subplotpars)
        grid = self.figure.add_gridspec(
            1 + prepared.panel_count,
            len(scene.fields),
            height_ratios=[4] + [1] * prepared.panel_count,
        )
        updates: list[Update] = []
        for column, (name, field) in enumerate(scene.fields.items()):
            ax = self.figure.add_subplot(
                grid[0, column], projection="3d" if scene.env.n_dims == 3 else None
            )
            if scene.env.n_dims == 3:
                # Artists draw in zorder, not by depth, so the overlays (zorder
                # 100 and up) stay over the field's voxels from every view.
                cast("Any", ax).computed_zorder = False  # an Axes3D
            updates.append(self._field(ax, name, field, start))
            if scene.env.n_dims in (2, 3):
                _colorbar(ax, prepared.field_scales[name])
            ax.set_title(name)
            updates.extend(self._spatial(ax))
        row = 1
        panels: list[Panel] = []
        if prepared.track_extents is not None:
            for column, (name, field) in enumerate(scene.fields.items()):
                ax = self.figure.add_subplot(grid[row, column])
                panels.append(track_panel(ax, prepared, name, field))
            row += 1
        for signals in prepared.signal_groups.values():
            panels.append(
                signal_panel(self.figure.add_subplot(grid[row, :]), prepared, signals)
            )
            row += 1
        for raster in scene._overlay_data.spike_rasters:
            panels.append(
                raster_panel(self.figure.add_subplot(grid[row, :]), prepared, raster)
            )
            row += 1
        if scene._overlay_data.epochs:
            panels.append(epoch_panel(self.figure.add_subplot(grid[row, :]), prepared))
        updates += [panel.update for panel in panels]
        prefix = "" if scene.title is None else f"{scene.title} — "
        title = self.figure.suptitle("")
        updates.append(lambda time: title.set_text(f"{prefix}t = {time:.3f} s"))
        for update in updates:
            update(start)
        self.figure.tight_layout(rect=(0, 0, 1, 0.95))
        self._updates = updates

    def _field(self, ax: Any, name: str, field: Any, time: float) -> Update:
        """Draw a field once; later frames update its values in place."""
        env = self.scene.env
        scale = self.prepared.field_scales[name]
        low, high = scale.vmin, scale.vmax
        cmaps: dict[bool, Any] = {False: scale.cmap}
        if scale.opaque_from is not None or scale.max_opacity < 1:
            from dataclasses import replace

            from matplotlib.colors import ListedColormap

            # Low values fade out so a video below shows through them, and
            # no value is more opaque than the field's max_opacity.
            cmaps[True] = ListedColormap(scale.colors())
            if scale.max_opacity < 1:
                cmaps[False] = ListedColormap(replace(scale, opaque_from=None).colors())
        if env.n_dims == 3:
            # No video is drawn below a 3-D field, so only max_opacity applies.
            cells, faces = self._field3d(
                ax, self.prepared.field_sample(field, time), cmaps[False], low, high
            )

            def update3d(time: float) -> None:
                colors = _cell_colors(
                    self.prepared.field_sample(field, time), cmaps[False], low, high
                )
                cells.set_facecolor(np.repeat(colors, faces, axis=0))

            return update3d

        from matplotlib.cm import ScalarMappable
        from matplotlib.lines import Line2D

        from neurospatial.layout import _cell_shape

        shape = "line" if env.n_dims == 1 else _cell_shape(env.binning)
        # Where the field is drawn along x: its distance along a track, or
        # a 1-D environment's own coordinate.
        extents = _track_extents(env) if shape in ("line", "track") else None
        if shape == "grid":
            from neurospatial.geometry import require_grid_context
            from neurospatial.layout.helpers.utils import map_active_data_to_grid

            grid, _ = require_grid_context(
                env.binning, "animation", fix="use a cell renderer"
            )
        state: dict[str, Any] = {"artists": []}

        def draw(values: np.ndarray, below: bool) -> None:
            for artist in state["artists"]:
                artist.remove()
            before = set(ax.get_children())
            # A redraw must autoscale and color its first line like a new Axes.
            _fit_view(ax, np.empty((0, 2)))
            ax.set_autoscale_on(True)
            ax.set_prop_cycle(None)
            env.plot_field(
                values,
                ax=ax,
                cmap=cmaps[below],
                nan_color=None if below else "lightgray",
                vmin=low,
                vmax=high,
                colorbar=False,
                scale_bar=self.scene.scale_bar or False,
            )
            added = [artist for artist in ax.get_children() if artist not in before]
            state.update(
                artists=added,
                below=below,
                drawn=np.isfinite(values) if below else np.ones(len(values), bool),
                field=next(
                    (a for a in added if isinstance(a, (ScalarMappable, Line2D))), None
                ),
            )
            ax.set_title(name)
            if extents is not None:
                # One view for every frame: the track's extent and the field's
                # fixed scale, with zero, where position markers are drawn. A
                # missing row neither moves the axes nor hides the animal.
                track = (float(extents[0].min()), float(extents[1].max()))
                _fit_view(
                    ax,
                    np.array([[track[0], min(low, 0.0)], [track[1], max(high, 0.0)]]),
                )
            if extents is None:
                # The view covers positions tracked outside the environment.
                extent = self.prepared.spatial_extent()
                ax.set_xlim(_widened(ax.get_xlim(), extent[0]))
                ax.set_ylim(_widened(ax.get_ylim(), extent[1]))
            # Videos and overlays must not move the field's view.
            ax.set_xlim(ax.get_xlim())
            ax.set_ylim(ax.get_ylim())
            # Videos keep drawing after the field, whose artists were re-added.
            for image in [image for image in ax.images if image not in added]:
                image.remove()
                ax.add_image(image)

        def set_values(values: np.ndarray, below: bool) -> bool:
            """Update the drawn artist; False if this frame needs a redraw."""
            artist = state["field"]
            if artist is None or below != state["below"]:
                return False
            if shape == "line":
                artist.set_ydata(values)
            elif shape == "grid":
                # pcolormesh draws the transposed (dim0, dim1) grid.
                artist.set_array(
                    map_active_data_to_grid(
                        grid.shape, grid.active_mask, values, fill_value=np.nan
                    ).T
                )
            elif shape == "polygons":
                artist.set_array(np.ma.masked_invalid(values))  # type: ignore[no-untyped-call]
            elif shape == "triangles":
                artist.set_array(values)
            elif shape in ("hexagons", "points"):
                # Without a missing-value color only finite bins are drawn.
                drawn = np.isfinite(values) if below else state["drawn"]
                if shape == "points":
                    artist.set_offsets(env.bin_centers[drawn, :2])
                elif not np.array_equal(drawn, state["drawn"]):
                    return False
                artist.set_array(values[drawn])
            else:
                return False
            return True

        draw(self.prepared.field_sample(field, time), _video_below(self.scene, time))

        def update(time: float) -> None:
            values = self.prepared.field_sample(field, time)
            below = _video_below(self.scene, time)
            if not set_values(values, below):
                draw(values, below)

        return update

    def _field3d(
        self, ax: Any, values: np.ndarray, cmap: Any, low: float, high: float
    ) -> tuple[Any, int]:
        """Draw actual grid cells, or explicitly labelled centers without cell geometry.

        Returns the colored collection and its number of faces per bin.
        """
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        from neurospatial.environment._bin_mapping import _lattice
        from neurospatial.environment._comparison import _box_corners

        env = self.scene.env
        lattice = _lattice(env.binning)
        colors = _cell_colors(values, cmap, low, high)
        if lattice is not None:
            # All six faces of each active cell, including transformed grids.
            # Corner k of a cell is (low or high on x, y, z) by k's bits.
            faces = np.array(
                [
                    [0, 4, 6, 2],
                    [1, 5, 7, 3],
                    [0, 4, 5, 1],
                    [6, 2, 3, 7],
                    [4, 6, 7, 5],
                    [0, 2, 3, 1],
                ]
            )
            forward, grid = lattice
            vertices = _box_corners(grid) @ forward[:3, :3].T + forward[:3, 3]
            cells = Poly3DCollection(
                vertices[:, faces, :].reshape(-1, 4, 3),
                facecolors=np.repeat(colors, 6, axis=0),
                edgecolors=(0.2, 0.2, 0.2, 0.15),
                linewidths=0.2,
            )
            ax.add_collection3d(cells)
        else:
            cells = ax.scatter(*env.bin_centers.T, c=colors, marker="s", s=35)
            ax.text2D(
                0.02,
                0.02,
                "Values at bin centers (cell geometry unavailable)",
                transform=ax.transAxes,
                fontsize=8,
            )
        # The environment, widened to positions tracked outside it.
        ranges = self.prepared.spatial_extent()
        ax.set_xlim(*ranges[0])
        ax.set_ylim(*ranges[1])
        ax.set_zlim(*ranges[2])
        ax.set_box_aspect(np.maximum(np.ptp(ranges, axis=1), np.finfo(float).eps))
        for letter, setter in zip(
            "xyz", (ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), strict=True
        ):
            setter(f"{letter} ({env.units or 'units'})")
        return cells, 6 if lattice is not None else 1

    def _spatial(self, ax: Any) -> list[Update]:
        """Create the spatial overlays in drawing order, each with its update."""
        scene = self.scene
        data = scene._overlay_data
        if self._along_track:
            self._warn_left_out_along_track()
            updates: list[Update] = [
                self._position(ax, position) for position in data.positions
            ]
            updates += [self._bodyparts(ax, body) for body in data.bodypart_sets]
            updates += [self._events(ax, events) for events in data.events]
            return updates
        updates = [self._video(ax, video) for video in data.videos]
        if scene._region_names:
            if scene.env.n_dims == 2:
                _render_regions_matplotlib(
                    ax, scene.env, scene._region_names, scene.region_alpha
                )
            elif scene.env.n_dims == 3:
                for name in scene._region_names:
                    point = scene.env.regions[name].data
                    ax.scatter(*point, color="white", alpha=scene.region_alpha, s=50)
                    ax.text(*point, name)
        updates += [self._position(ax, position) for position in data.positions]
        updates += [self._bodyparts(ax, body) for body in data.bodypart_sets]
        updates += [self._heading(ax, heading) for heading in data.head_directions]
        updates += [
            self._object_vectors(ax, vectors) for vectors in data.object_vectors
        ]
        updates += [self._events(ax, events) for events in data.events]
        return updates

    def _warn_left_out_along_track(self) -> None:
        """Warn that a track's along-track panel leaves out planar overlays."""
        data = self.scene._overlay_data
        left_out = [
            name
            for name, present in (
                ("VideoOverlay", data.videos),
                ("HeadDirectionOverlay", data.head_directions),
                ("ObjectVectorOverlay", data.object_vectors),
                ("regions", self.scene._region_names),
            )
            if present
        ]
        if left_out:
            warnings.warn(
                f"The scene renderer draws this track's field along the track, so "
                f"its field panel leaves out {', '.join(left_out)}: directions, "
                "camera frames and region outlines have no place on an "
                "along-track axis. Positions, body parts and events are drawn at "
                "their distance along the track. To see them in the track's "
                "plane, use Animation.show(backend='fastplotlib') or "
                "backend='napari'.",
                UserWarning,
                stacklevel=_external_stacklevel(),
            )

    def _video(self, ax: Any, video: Any) -> Update:
        # A placeholder image keeps the overlay order; frames replace its data.
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        image_artist = ax.imshow(
            np.zeros((1, 1, 3), dtype=np.uint8),
            extent=video.env_bounds,
            origin="upper",
            alpha=video.alpha,
            zorder=-1 if video.z_order == "below" else 5,
            aspect=ax.get_aspect(),
            visible=False,
        )
        if video.transform_to_env is not None:
            from matplotlib.transforms import Affine2D

            image_artist.set_transform(
                Affine2D(video.transform_to_env.A) + ax.transData
            )
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

        def update(time: float) -> None:
            image = self.prepared.video_frame(video, time)
            image_artist.set_visible(image is not None)
            if image is None:
                return
            image_artist.set_data(image)
            if video.transform_to_env is not None:
                image_artist.set_extent(
                    (-0.5, image.shape[1] - 0.5, image.shape[0] - 0.5, -0.5)
                )

        return update

    def _position(self, ax: Any, position: Any) -> Update:
        trail = _Segments(
            ax,
            max(self.prepared.trail_capacity(position) - 1, 0),
            color=position.color,
            zorder=100,
        )
        marker = _scatter(
            ax,
            s=_marker_area(position.size, dpi=self.figure.dpi),
            color=position.color,
            edgecolor="white",
            zorder=101,
        )

        def update(time: float) -> None:
            point = self.prepared.sample(position, position.data, time)
            if position.trail_length:
                segments, alphas = self.prepared.trail(position, time)
                segments = self._shown(segments)
                if self._along_track:
                    # As in the along-track panel, a step between two
                    # segments of the track is not drawn: a line between them
                    # would cross distances the animal never passed.
                    piece = np.searchsorted(
                        self.prepared.segment_starts, segments[:, :, 0], "right"
                    )
                    same = piece[:, 0] == piece[:, 1]
                    segments, alphas = segments[same], alphas[same]
                trail.set(segments, alpha=alphas)
            _set_points(marker, self._shown(point[None]))

        return update

    def _bodyparts(self, ax: Any, body: Any) -> Update:
        markers = [
            _scatter(
                ax,
                color=body.colors[name],
                s=_marker_area(8.0, dpi=self.figure.dpi),
                zorder=101,
            )
            for name in body.bodyparts
        ]
        # The skeleton draws in its own style, as in every view.
        style = body.skeleton
        skeleton = _Segments(
            ax,
            0 if style is None else len(style.edges),
            color="white" if style is None else style.edge_color,
            linewidth=None if style is None else style.edge_width,
            zorder=100,
        )

        def update(time: float) -> None:
            pose = self.prepared.pose(body, time)
            for marker, point in zip(markers, pose.points, strict=True):
                _set_points(marker, self._shown(point[None]))
            skeleton.set(self._shown(pose.skeleton))

        return update

    def _heading(self, ax: Any, heading: Any) -> Update:
        if ax.name == "3d":
            # A 3-D quiver cannot move in place; replace just this artist.
            state: dict[str, Any] = {"quiver": None}

            def update3d(time: float) -> None:
                if state["quiver"] is not None:
                    state["quiver"].remove()
                    state["quiver"] = None
                arrow = self.prepared.heading_arrow(heading, time)
                if arrow is not None:
                    point, direction = arrow
                    state["quiver"] = ax.quiver(
                        *point,
                        *direction,
                        color=_head_direction_color(heading.color, direction),
                        linewidth=_points(heading.width, dpi=self.figure.dpi),
                        zorder=103,
                    )

            return update3d
        from matplotlib.patches import FancyArrowPatch

        # Its length is in environment units, but its line width is in screen
        # pixels: an arrow of the "simple" style is measured in points.
        arrow = ax.add_artist(
            FancyArrowPatch(
                (0.0, 0.0),
                (1.0, 0.0),
                arrowstyle="simple,tail_width=1,head_width=3,head_length=4.5",
                mutation_scale=_points(heading.width, dpi=self.figure.dpi),
                linewidth=0,
                shrinkA=0,
                shrinkB=0,
                zorder=103,
                visible=False,
            )
        )

        def update(time: float) -> None:
            geometry = self.prepared.heading_arrow(heading, time)
            arrow.set_visible(geometry is not None)
            if geometry is not None:
                point, direction = geometry
                arrow.set_positions(point, point + direction)
                arrow.set_color(_head_direction_color(heading.color, direction))

        return update

    def _object_vectors(self, ax: Any, vectors: Any) -> Update:
        # Static object coordinates have no time axis.
        n_objects = np.atleast_2d(vectors.object_positions).shape[-2]
        markers = [
            _scatter(
                ax,
                color=vectors.color,
                marker=vectors.object_marker,
                s=_marker_area(vectors.object_size, dpi=self.figure.dpi),
                zorder=103,
            )
            for _ in range(n_objects if vectors.show_objects else 0)
        ]
        lines = _Segments(
            ax, n_objects, color=vectors.color, linewidth=vectors.linewidth, zorder=102
        )

        def update(time: float) -> None:
            animal = self.prepared.sample(vectors, vectors.animal_positions, time)
            objects = vectors.object_positions
            if objects.ndim == 3:
                objects = self.prepared.sample(vectors, objects, time)
            objects = np.atleast_2d(objects)
            opacity = 1.0
            if vectors.firing_rates is not None:
                rate = self.prepared.sample(
                    vectors, vectors.firing_rates, time, name="firing_rates"
                )
                opacity = _rate_opacity(float(rate), vectors._rate_peak)
            finite = np.isfinite(objects).all(axis=1)
            if vectors.show_objects:
                for marker, point in zip(markers, objects, strict=True):
                    _set_points(marker, point[None])
            segments = (
                [np.array([animal, point]) for point in objects[finite]]
                if np.isfinite(animal).all()
                else []
            )
            lines.set(segments, alpha=opacity)

        return update

    def _events(self, ax: Any, events: Any) -> Update:
        markers = {
            name: _scatter(
                ax,
                color="none",
                marker=events.markers[name],
                s=_marker_area(events.size, dpi=self.figure.dpi),
                linewidths=events.border_width,
                zorder=104,
            )
            for name in events.event_positions
        }

        drawn: dict[str, tuple[int, ...]] = {}

        def update(time: float) -> None:
            for name, shown in self.prepared.events(events, time).items():
                if drawn.get(name) == shown.key:
                    continue
                drawn[name] = shown.key
                # One collection per event type; each marker keeps its own
                # fade, applied to its face and border alike.
                face = np.tile(to_rgba(events.colors[name]), (len(shown.opacity), 1))
                edge = np.tile(to_rgba(events.border_color), (len(shown.opacity), 1))
                face[:, 3] = edge[:, 3] = shown.opacity
                markers[name].set_facecolor(face)
                markers[name].set_edgecolor(edge)
                _set_points(markers[name], self._shown(shown.positions))

        return update


def _colorbar(ax: Any, scale: Any) -> None:
    """A colorbar of ``scale`` beside ``ax``, marking each clipped end."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    ax.figure.colorbar(
        ScalarMappable(Normalize(scale.vmin, scale.vmax), cmap=scale.cmap),
        ax=ax,
        label=scale.label,
        extend=scale.extend_name,
    )


def _cell_colors(values: np.ndarray, cmap: Any, low: float, high: float) -> np.ndarray:
    """RGBA per bin; missing bins are translucent gray, unlike observed zeros."""
    from matplotlib import colormaps
    from matplotlib.colors import Normalize

    colors = colormaps.get_cmap(cmap)(
        Normalize(low, high)(np.nan_to_num(values, nan=low))
    )
    colors[~np.isfinite(values)] = (0.75, 0.75, 0.75, 0.4)
    return cast("np.ndarray", colors)


def _render_regions_matplotlib(
    ax: Any, env: Any, region_names: Sequence[str], region_alpha: float
) -> None:
    """Render environment regions as patches on matplotlib axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axes to render on
    env : Environment
        Environment with regions
    region_names : sequence of str
        The regions to draw.
    region_alpha : float
        Alpha transparency for regions (0-1)

    Notes
    -----
    Uses PathPatch for polygon regions, leaving their holes unfilled, and
    round markers for point regions, ``_POINT_REGION_SIZE`` screen pixels wide
    whatever the environment's units.
    """
    from matplotlib.patches import PathPatch

    from neurospatial.regions.plot import _polygon_path

    for region_name in region_names:
        region = env.regions[region_name]
        if region.kind == "point":
            ax.scatter(
                *region.data,
                s=_marker_area(_POINT_REGION_SIZE, dpi=ax.figure.dpi),
                color="white",
                alpha=region_alpha,
                zorder=99,
            )
        elif region.kind == "polygon":
            ax.add_patch(
                PathPatch(
                    _polygon_path(region.data),
                    facecolor="white",
                    edgecolor="white",
                    alpha=region_alpha,
                    zorder=99,
                )
            )


class Panel(NamedTuple):
    """A scientific panel against time, built once and updated per time.

    ``prepare`` reads the panel's data at a time without touching artists,
    so a native view can run it on a worker thread; ``apply`` sets the
    panel's artists to that data.
    """

    prepare: Callable[[float], Any]
    apply: Callable[[float, Any], None]

    def update(self, time: float) -> None:
        """Prepare and apply one time."""
        self.apply(time, self.prepare(time))


def _time_axis(
    ax: Any,
    prepared: PreparedScene,
    *,
    cursor_visible: bool = True,
    cursor_color: Any = "red",
) -> Update:
    """Style a time panel; its update centers the window and cursor."""
    ax.set_facecolor("#20252b")
    cursor = ax.axvline(0.0, color=cursor_color, linewidth=1, visible=cursor_visible)
    ax.set_xlabel("Time (s)")

    def update(time: float) -> None:
        ax.set_xlim(*prepared.bounds(time))
        cursor.set_xdata([time, time])

    return update


def signal_panel(ax: Any, prepared: PreparedScene, signals: list[Any]) -> Panel:
    """Signals sharing a panel, each a line through its samples in the window."""
    lines = [
        ax.plot(
            [],
            [],
            color=signal.color,
            linewidth=signal.linewidth,
            alpha=signal.alpha,
            label=signal.label,
        )[0]
        for signal in signals
    ]
    if any(signal.label for signal in signals):
        ax.legend(loc="upper right", fontsize="small")
    ax.set_ylim(*prepared.signal_limits(signals))
    # A panel's signals share one cursor, styled by its first signal.
    time_axis = _time_axis(
        ax,
        prepared,
        cursor_visible=signals[0].show_cursor,
        cursor_color=signals[0].cursor_color,
    )

    def prepare(time: float) -> list[tuple[np.ndarray, np.ndarray]]:
        return [prepared.signal_window(signal, time) for signal in signals]

    def apply(time: float, windows: list[tuple[np.ndarray, np.ndarray]]) -> None:
        for line, window in zip(lines, windows, strict=True):
            line.set_data(*window)
        time_axis(time)

    return Panel(prepare, apply)


def _label_step(ax: Any, n_rows: int) -> int:
    """Label every ``step``-th of ``n_rows`` rows so the labels never touch.

    As many labels fit as the axes' height holds lines of its tick-label
    font, at 1.6 times the font size apart.
    """
    import math

    from matplotlib import rcParams
    from matplotlib.font_manager import FontProperties

    size = FontProperties(size=rcParams["ytick.labelsize"]).get_size_in_points()
    height = ax.get_position().height * ax.figure.get_figheight() * 72
    fit = max(1, int(height // (1.6 * size)))
    return max(1, math.ceil(n_rows / fit))


def raster_panel(ax: Any, prepared: PreparedScene, raster: Any) -> Panel:
    """A spike raster: one row of ticks per unit, labeled by unit id."""
    from matplotlib.collections import LineCollection

    units = range(len(raster.spike_times))
    # One collection for every unit: the ticks share their style.
    ticks = ax.add_collection(
        LineCollection([], colors=raster.color, linewidths=raster.linewidth),
        autolim=False,
    )
    # Fixed rows: the limits Matplotlib fits when every unit has a spike
    # in view, so rows stay put while units fall silent.
    ax.update_datalim([(0.0, -0.4), (0.0, len(units) - 0.6)])
    ax.autoscale_view(scalex=False)
    ax.set_ylim(ax.get_ylim())
    step = _label_step(ax, len(units))
    shown = units[::step]
    ax.set_yticks(shown, [str(raster.unit_ids[row]) for row in shown])
    ax.set_ylabel("Unit" if step == 1 else f"Unit (1 in {step} labelled)")
    time_axis = _time_axis(ax, prepared)

    def apply(time: float, segments: np.ndarray) -> None:
        ticks.set_segments(segments)
        time_axis(time)

    return Panel(lambda time: prepared.raster_ticks(raster, time), apply)


def epoch_panel(ax: Any, prepared: PreparedScene) -> Panel:
    """Every epoch overlay as shaded intervals, one row each."""
    epochs = prepared.scene._overlay_data.epochs
    for number, epoch in enumerate(epochs):
        # One collection per overlay: a recording can hold thousands of epochs.
        starts, stops = epoch.intervals.T
        ax.broken_barh(
            np.column_stack([starts, stops - starts]),
            (number - 0.35, 0.7),
            facecolors=epoch.color,
            alpha=epoch.alpha,
        )
    ax.set_yticks(range(len(epochs)), [e.label for e in epochs])
    time_axis = _time_axis(ax, prepared)
    return Panel(
        lambda time: None,  # noqa: ARG005  # Panel callback signature
        lambda time, _: time_axis(time),  # Panel callback signature
    )  # Panel callback signature


def track_panel(
    ax: Any,
    prepared: PreparedScene,
    name: str,
    field: Any,
    *,
    colorbar: bool = True,
) -> Panel:
    """A field along the track against time, with the observed positions.

    The field is one mesh image of (time interval, track bin) cells, so a
    frame costs one image however many samples the window holds.
    """
    from matplotlib import rcParams
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.image import PcolorImage

    scale = prepared.track_scales[name]
    # Clipped to the axes, the mesh takes no part in the layout.
    cells = PcolorImage(
        ax,
        cmap=scale.cmap,
        norm=Normalize(scale.vmin, scale.vmax),
        visible=False,
        in_layout=False,
    )
    ax.add_image(cells)
    if prepared.projection is not None and colorbar:
        _colorbar(ax, scale)
    assert prepared.track_extents is not None
    starts, stops = prepared.track_extents
    ax.set_ylim(float(np.min(starts)), float(np.max(stops)))
    ax.set_ylabel(f"Position ({prepared.track_env.units or 'units'})")
    ax.set_title(f"{name} along track")
    # Drawn like one Line2D per observed segment.
    positions = LineCollection(
        [],
        linewidths=1,
        capstyle=rcParams["lines.solid_capstyle"],
        joinstyle=rcParams["lines.solid_joinstyle"],
        zorder=3,
    )
    ax.add_collection(positions, autolim=False)

    time_axis = _time_axis(ax, prepared)

    def apply(time: float, window: TrackWindow) -> None:
        # Missing cells are masked: transparent over the panel's background.
        cells.set_visible(window.values.shape[1] > 0)
        if window.values.shape[1]:
            cells.set_data(
                window.time_edges,
                window.track_edges,
                np.ma.masked_invalid(window.values),  # type: ignore[no-untyped-call]
            )
        # Matplotlib's stubs omit the (n, 2, 2) array input it accepts.
        positions.set_segments(cast("Any", window.paths))
        positions.set_color(window.path_colors)
        time_axis(time)

    return Panel(lambda time: prepared.track_window(field, time), apply)


def export_scene(
    scene: Any,
    path: Path,
    *,
    dpi: int,
    figsize: tuple[float, float] | None,
    **options: Any,
) -> Path:
    """Stream complete scene frames to a file, replacing only on success.

    ``options`` are those of :func:`~neurospatial.animation._export.prepare_export`.
    With ``n_workers > 1`` worker processes render equivalent scenes.
    """
    from neurospatial.animation._export import prepare_export
    from neurospatial.animation._prepared import iter_observation_clocks

    plan = prepare_export(
        path,
        scene.frame_times,
        title=scene.title,
        sample_times=iter_observation_clocks(scene),
        **options,
    )
    plan.require_writer()
    if plan.n_workers > 1:
        from neurospatial.animation._export_workers import render_in_workers

        return plan.write_frames(
            render_in_workers(
                scene, plan.steps(), dpi=dpi, figsize=figsize, n_workers=plan.n_workers
            )
        )
    renderer = SceneRenderer(scene, dpi=dpi, figsize=figsize)
    try:
        return plan.write(renderer.render)
    finally:
        renderer.close()
