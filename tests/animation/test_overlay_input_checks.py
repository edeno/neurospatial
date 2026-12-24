"""Overlay inputs that would draw something wrong are refused or warned about."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from neurospatial import Environment
from neurospatial.animation import (
    Animation,
    EpochOverlay,
    EventOverlay,
    HeadDirectionOverlay,
    SpikeRasterOverlay,
    TimeSeriesOverlay,
    VideoOverlay,
)
from neurospatial.animation._prepared import PreparedScene
from neurospatial.ops.transforms import VideoCalibration, calibrate_from_scale_bar

FRAME_TIMES = np.arange(41) * 0.1  # 0 to 4 s


@pytest.fixture(scope="module")
def arena() -> Environment:
    return Environment.from_polygon(box(0, 0, 160, 120), bin_size=20.0, units="cm")


def scene_with(env, *overlays, frame_times=FRAME_TIMES):
    return Animation(
        env,
        np.ones((len(frame_times), env.n_bins)),
        frame_times=frame_times,
        overlays=list(overlays),
    )


EVENTS = {"reward": np.array([1.0, 2.0]), "lick": np.array([1.5, 2.5, 3.0])}


class TestEventPositionsNameEveryEventType:
    def test_a_type_without_positions_is_refused(self):
        with pytest.raises(
            ValueError, match=r"no positions for event types \['lick'\]"
        ):
            EventOverlay(EVENTS, event_positions={"reward": np.array([[50.0, 25.0]])})

    def test_a_misspelled_type_is_named_with_the_one_it_leaves_out(self):
        with pytest.raises(
            ValueError, match=r"\['lick'\] and positions for \['licks'\]"
        ):
            EventOverlay.from_fixed_positions(
                EVENTS,
                {"reward": np.array([[50.0, 25.0]]), "licks": np.array([[80.0, 80.0]])},
            )

    def test_one_array_places_every_type(self, arena):
        overlay = EventOverlay(EVENTS, event_positions=np.array([[50.0, 25.0]]))
        with scene_with(arena, overlay) as scene:
            shown = PreparedScene(scene).events(scene._overlay_data.events[0], 4.0)
        assert {name: events.positions.tolist() for name, events in shown.items()} == {
            "reward": [[50.0, 25.0]] * 2,
            "lick": [[50.0, 25.0]] * 3,
        }

    def test_one_array_must_fit_every_type(self):
        with pytest.raises(ValueError, match="event_positions for 'reward'"):
            EventOverlay(EVENTS, event_positions=np.zeros((3, 2)))


class TestHeadingsInDegrees:
    # Half a turn a second: the trace crosses 0/360 degrees twice.
    RADIANS = np.mod(np.pi * FRAME_TIMES, 2 * np.pi)

    def test_degrees_are_reported_and_drawn_as_given(self, arena):
        overlay = HeadDirectionOverlay(np.degrees(self.RADIANS), times=FRAME_TIMES)
        with pytest.warns(UserWarning, match="HeadDirectionOverlay.*degrees"):
            scene = scene_with(arena, overlay)
        with scene:
            np.testing.assert_array_equal(
                scene._overlay_data.head_directions[0].data, np.degrees(self.RADIANS)
            )

    @pytest.mark.parametrize("as_vectors", [False, True])
    def test_radians_and_unit_vectors_are_not(self, arena, as_vectors):
        headings = self.RADIANS
        if as_vectors:
            headings = np.column_stack([np.cos(headings), np.sin(headings)])
        scene_with(arena, HeadDirectionOverlay(headings, times=FRAME_TIMES)).close()


class TestVideoCalibrationFrameSize:
    CALIBRATION = VideoCalibration(
        calibrate_from_scale_bar((0, 0), (16, 0), 160.0, frame_size_px=(16, 12)),
        frame_size_px=(16, 12),
    )

    @staticmethod
    def camera(width, height):
        return np.zeros((len(FRAME_TIMES), height, width, 3), dtype=np.uint8)

    def test_a_copy_of_another_size_is_refused(self, arena):
        overlay = VideoOverlay(self.camera(8, 6), calibration=self.CALIBRATION)
        with pytest.raises(ValueError, match=r"16x12 pixel frames.*frames are 8x6"):
            scene_with(arena, overlay)

    @pytest.mark.parametrize(
        "processing", [{}, {"downsample": 2}, {"crop": (4, 2, 8, 6)}]
    )
    def test_size_is_compared_before_crop_and_downsample(self, arena, processing):
        overlay = VideoOverlay(
            self.camera(16, 12), calibration=self.CALIBRATION, **processing
        )
        scene_with(arena, overlay).close()


class TestOverlaysOffTheAnimationClock:
    """FRAME_TIMES runs from 0 to 4 s."""

    TIMES = np.array([1.0, 2.5, 3.0])

    @staticmethod
    def built_from(times):
        return {
            "events": EventOverlay(
                {"reward": times[:1], "lick": times[1:]},
                event_positions=np.array([[50.0, 25.0]]),
            ),
            "spikes": SpikeRasterOverlay([times, times[:0], times[1:]]),
            "epochs": EpochOverlay(np.column_stack([times, times + 0.1])),
            "signal": TimeSeriesOverlay(np.arange(3.0), times),
        }

    @pytest.mark.parametrize("kind", ["events", "spikes", "epochs", "signal"])
    def test_times_on_another_clock_are_reported_with_both_ranges(self, arena, kind):
        overlay = self.built_from(self.TIMES + 1e6)[kind]
        with pytest.warns(
            UserWarning,
            match=r"nothing during the animation.*1000001\.000.*from 0\.000 to 4\.000 s",
        ):
            scene_with(arena, overlay).close()

    @pytest.mark.parametrize("kind", ["events", "spikes", "epochs", "signal"])
    @pytest.mark.parametrize(
        "times", [[1.0, 1e6, 2e6], [-9.0, -8.0, 9.0]], ids=["one inside", "both sides"]
    )
    def test_a_selected_window_with_few_or_no_events_is_ordinary(
        self, arena, kind, times
    ):
        scene_with(arena, self.built_from(np.array(times))[kind]).close()

    def test_empty_overlays_are_ordinary(self, arena):
        scene_with(
            arena,
            EventOverlay(np.empty(0), event_positions=np.array([[50.0, 25.0]])),
            SpikeRasterOverlay([np.empty(0)]),
        ).close()
