"""Overlays drawn in arena coordinates refuse a polar environment.

A polar environment's axes are ``(distance, angle)`` around the animal, so an
allocentric heading arrow, a pose, an object-vector line or a camera frame
drawn on them would look plausible and mean nothing. Rows already in
``(distance, angle)`` are drawn, with the angle on a circle.
"""

from __future__ import annotations

import numpy as np
import pytest

from neurospatial import Environment
from neurospatial._exceptions import CartesianOnlyError
from neurospatial.animation import Animation
from neurospatial.animation._prepared import PreparedScene
from neurospatial.animation.overlays import (
    BodypartOverlay,
    EventOverlay,
    HeadDirectionOverlay,
    ObjectVectorOverlay,
    PositionOverlay,
    VideoOverlay,
    _convert_overlays_to_data,
)

FRAME_TIMES = np.array([0.0, 1.0, 2.0])
POLAR_ROWS = np.array([[5.0, 0.0], [15.0, 0.5], [25.0, -0.5]])  # (cm, rad)


@pytest.fixture(scope="module")
def polar() -> Environment:
    return Environment.from_polar_egocentric(
        distance_range=(0.0, 40.0),
        angle_range=(-np.pi, np.pi),
        distance_bin_size=10.0,
        angle_bin_size=np.pi / 4,
    )


ARENA_OVERLAYS = {
    "HeadDirectionOverlay": lambda: HeadDirectionOverlay(
        headings=np.zeros(3), times=FRAME_TIMES
    ),
    "BodypartOverlay": lambda: BodypartOverlay(
        data={"nose": POLAR_ROWS}, times=FRAME_TIMES
    ),
    "ObjectVectorOverlay": lambda: ObjectVectorOverlay(
        object_positions=np.array([[10.0, 0.0]]),
        animal_positions=POLAR_ROWS,
        times=FRAME_TIMES,
    ),
    "VideoOverlay": lambda: VideoOverlay(source=np.zeros((3, 8, 8, 3), np.uint8)),
}


@pytest.mark.parametrize("name", ARENA_OVERLAYS)
def test_arena_overlays_refuse_a_polar_environment(polar, name):
    with pytest.raises(CartesianOnlyError, match=f"{name} does not work"):
        _convert_overlays_to_data(
            [ARENA_OVERLAYS[name]()], FRAME_TIMES, len(FRAME_TIMES), polar
        )


def test_position_overlay_draws_polar_rows(polar):
    """Positions in the environment's own (distance, angle) rows still draw."""
    data, _ = _convert_overlays_to_data(
        [PositionOverlay(positions=POLAR_ROWS, times=FRAME_TIMES)],
        FRAME_TIMES,
        len(FRAME_TIMES),
        polar,
    )

    np.testing.assert_allclose(data.positions[0].data, POLAR_ROWS)


class TestAngleAcrossTheEdgeOfTheRange:
    """An object passing behind the animal, from +3.1 to -3.1 rad."""

    TIMES = np.array([0.0, 0.1, 0.2])
    ROWS = np.array([[20.0, 3.0], [20.0, 3.1], [20.0, -3.1]])

    def scene(self, polar, *overlays, times=TIMES):
        return Animation(
            polar,
            np.ones((len(times), polar.n_bins)),
            frame_times=times,
            overlays=list(overlays),
        )

    def test_a_sample_between_them_stays_behind_the_animal(self, polar):
        overlay = PositionOverlay(self.ROWS, times=self.TIMES, trail_length=5)
        with self.scene(polar, overlay) as scene:
            prepared = PreparedScene(scene)
            position = scene._overlay_data.positions[0]
            between = prepared.sample(position, position.data, 0.125).copy()
            segments, _ = prepared.trail(position, 0.2)
        # A quarter of the way along the short turn of 0.083 rad through pi.
        np.testing.assert_allclose(between, [20.0, 3.1 + (2 * np.pi - 6.2) / 4])
        # The trail does not cross the plot to reach the other side.
        np.testing.assert_array_equal(segments, [self.ROWS[:2]])

    @pytest.mark.parametrize("fraction", [0.25, 0.75])
    def test_resampling_and_events_agree(self, polar, fraction):
        time = 0.1 + 0.1 * fraction
        turned = 3.1 + (2 * np.pi - 6.2) * fraction
        expected = turned if turned <= np.pi else turned - 2 * np.pi
        events = EventOverlay(
            np.array([time]), positions=self.ROWS, position_times=self.TIMES
        )
        overlay = PositionOverlay(self.ROWS, times=self.TIMES)
        with self.scene(polar, overlay, events) as scene:
            data = scene._overlay_data
            on_clock = data.positions[0].on_clock(np.array([0.1, time]))
            np.testing.assert_allclose(on_clock.data[1], [20.0, expected])
            np.testing.assert_allclose(
                data.events[0].event_positions["event"], [[20.0, expected]]
            )

    def test_a_range_from_zero_to_a_full_turn_keeps_its_own_angles(self):
        env = Environment.from_polar_egocentric(
            distance_range=(0.0, 40.0),
            angle_range=(0.0, 2 * np.pi),
            distance_bin_size=10.0,
            angle_bin_size=np.pi / 4,
        )
        rows = np.array([[20.0, 3.0], [20.0, 3.4], [20.0, 6.2]])
        with self.scene(env, PositionOverlay(rows, times=self.TIMES)) as scene:
            position = scene._overlay_data.positions[0]
            data = position.on_clock(np.array([0.05, 0.15])).data
        # Behind the animal is the middle of this range, not its edge.
        np.testing.assert_allclose(data[:, 1], [3.2, 4.8])

    @pytest.mark.parametrize("low", [0.0, -np.pi, np.pi / 2])
    @pytest.mark.parametrize("turns", [0, 1, -2])
    def test_one_direction_is_drawn_at_one_place(self, low, turns):
        """Samples stored a full turn away, on them, between them and as events."""
        env = Environment.from_polar_egocentric(
            distance_range=(0.0, 40.0),
            angle_range=(low, low + 2 * np.pi),
            distance_bin_size=10.0,
            angle_bin_size=np.pi / 4,
        )
        inside = low + np.array([5.0, 5.2, 5.4])
        rows = np.column_stack([np.full(3, 20.0), inside + 2 * np.pi * turns])
        query = np.array([0.0, 0.05, 0.1, 0.15, 0.2])
        expected = low + np.array([5.0, 5.1, 5.2, 5.3, 5.4])
        overlays = [
            PositionOverlay(rows, times=self.TIMES, trail_length=5),
            EventOverlay(query, positions=rows, position_times=self.TIMES),
            EventOverlay(self.TIMES, event_positions=rows),
        ]
        original = rows.copy()
        with self.scene(env, *overlays) as scene:
            data = scene._overlay_data
            prepared = PreparedScene(scene)
            marker = [
                prepared.sample(data.positions[0], data.positions[0].data, time)[1]
                for time in query
            ]
            segments, _ = prepared.trail(data.positions[0], 0.2)
        np.testing.assert_allclose(marker, expected)
        np.testing.assert_allclose(segments[:, :, 1], [inside[:2], inside[1:]])
        along, fixed = (item.event_positions["event"][:, 1] for item in data.events)
        np.testing.assert_allclose(along, expected)
        np.testing.assert_allclose(fixed, inside)
        np.testing.assert_array_equal(rows, original)
