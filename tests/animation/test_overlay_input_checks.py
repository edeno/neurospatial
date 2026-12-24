"""Overlay inputs that would draw something wrong are refused or warned about."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from neurospatial import Environment
from neurospatial.animation import (
    Animation,
    EventOverlay,
)
from neurospatial.animation._prepared import PreparedScene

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
