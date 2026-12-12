import pytest

from src.counter import BidirectionalCounter


@pytest.fixture
def counter():

    return BidirectionalCounter(
        line_start=(0, 100),
        line_end=(500, 100),
        entry_direction="negative_to_positive",
        tolerance=10
    )


# 1. Entry
def test_entry(counter):

    counter.update(1, (250, 70), 1)
    counter.update(1, (250, 100), 2)
    counter.update(1, (250, 130), 3)

    assert counter.in_count == 1
    assert counter.out_count == 0


# 2. Exit
def test_exit(counter):

    counter.update(1, (250, 130), 1)
    counter.update(1, (250, 100), 2)
    counter.update(1, (250, 70), 3)

    assert counter.in_count == 0
    assert counter.out_count == 1


# 3. Person turning back
def test_turn_back(counter):

    counter.update(1, (250, 70), 1)
    counter.update(1, (250, 100), 2)
    counter.update(1, (250, 70), 3)

    assert counter.get_counts()["total"] == 0


# 4. Boundary jitter
def test_boundary_jitter(counter):

    positions = [70, 95, 103, 98, 105, 99, 70]

    for frame, y in enumerate(positions):

        counter.update(1, (250, y), frame)

    assert counter.get_counts()["total"] == 0


# 5. Fast crossing
def test_fast_crossing(counter):

    counter.update(1, (250, 50), 1)
    counter.update(1, (250, 150), 2)

    assert counter.in_count == 1


# 6. Same person entering and exiting
def test_same_person_enters_and_exits(counter):

    counter.update(1, (250, 70), 1)
    counter.update(1, (250, 130), 2)
    counter.update(1, (250, 70), 3)

    assert counter.in_count == 1
    assert counter.out_count == 1


# 7. Multiple people
def test_multiple_people(counter):

    counter.update(1, (150, 70), 1)
    counter.update(2, (350, 70), 1)

    counter.update(1, (150, 130), 2)
    counter.update(2, (350, 130), 2)

    assert counter.in_count == 2


# 8. Opposite directions
def test_opposite_directions(counter):

    counter.update(1, (150, 70), 1)
    counter.update(2, (350, 130), 1)

    counter.update(1, (150, 130), 2)
    counter.update(2, (350, 70), 2)

    assert counter.in_count == 1
    assert counter.out_count == 1


# 9. Outside counting boundary
def test_outside_boundary(counter):

    counter.update(1, (600, 70), 1)
    counter.update(1, (600, 130), 2)

    assert counter.get_counts()["total"] == 0


# 10. Temporary disappearance
def test_temporary_disappearance(counter):

    counter.update(1, (250, 70), 1)
    counter.update(1, (250, 130), 15)
    counter.update(1, (250, 140), 16)

    assert counter.in_count == 1


# 11. Expired tracking ID
def test_expired_track(counter):

    counter.update(1, (250, 70), 1)
    counter.update(1, (250, 130), 100)

    assert counter.get_counts()["total"] == 0


# 12. Starting inside tolerance zone
def test_starts_inside_zone(counter):

    counter.update(1, (250, 100), 1)
    counter.update(1, (250, 130), 2)

    assert counter.get_counts()["total"] == 0


# 13. Reset
def test_reset(counter):

    counter.update(1, (250, 70), 1)
    counter.update(1, (250, 130), 2)

    counter.reset()

    assert counter.get_counts()["total"] == 0
    assert len(counter.events) == 0
    assert len(counter.track_states) == 0


# 14. Reversed entry direction
def test_reversed_entry_direction():

    counter = BidirectionalCounter(
        (0, 100),
        (500, 100),
        entry_direction="positive_to_negative",
        tolerance=10
    )

    counter.update(1, (250, 130), 1)
    counter.update(1, (250, 70), 2)

    assert counter.in_count == 1


# 15. Crossing confirmation
def test_crossing_confirmation():

    counter = BidirectionalCounter(
        (0, 100),
        (500, 100),
        tolerance=10,
        confirmation_frames=3
    )

    counter.update(1, (250, 70), 1)
    counter.update(1, (250, 130), 2)

    assert counter.in_count == 0

    counter.update(1, (250, 135), 3)

    assert counter.in_count == 0

    counter.update(1, (250, 140), 4)

    assert counter.in_count == 1


# 16. Reject temporary position jumps
def test_reject_temporary_position_jump():

    counter = BidirectionalCounter(
        (0, 100),
        (500, 100),
        tolerance=10,
        confirmation_frames=3
    )

    counter.update(1, (250, 70), 1)
    counter.update(1, (250, 130), 2)
    counter.update(1, (250, 70), 3)

    assert counter.get_counts()["total"] == 0


# 17. Missing frames during confirmation
def test_missing_frame_confirmation():

    counter = BidirectionalCounter(
        (0, 100),
        (500, 100),
        tolerance=10,
        confirmation_frames=3
    )

    counter.update(1, (250, 70), 1)
    counter.update(1, (250, 130), 2)
    counter.update(1, (250, 130), 5)

    assert counter.in_count == 0


# 18. Position smoothing
def test_position_smoothing():

    counter = BidirectionalCounter(
        (0, 100),
        (500, 100),
        tolerance=10,
        smoothing_alpha=0.4
    )

    counter.update(1, (250, 70), 1)
    counter.update(1, (250, 130), 2)

    assert counter.in_count == 0


# 19 and 20. Simultaneous IN and OUT tests
@pytest.mark.parametrize("direction", ["IN", "OUT"])
def test_simultaneous_production_settings(direction):

    counter = BidirectionalCounter(
        (0, 100),
        (1279, 100),
        tolerance=15,
        confirmation_frames=2,
        smoothing_alpha=0.65,
        min_track_age=2,
        max_missing_frames=60
    )

    a, b = (
        (50, 150)
        if direction == "IN"
        else (150, 50)
    )

    for frame, y in enumerate(
        [a, a, b, b, b], 1
    ):

        for track_id, x in [
            (1, 1),
            (2, 1278)
        ]:

            counter.update(
                track_id,
                (x, y),
                frame
            )

    assert counter.get_counts()[direction.lower()] == 2


# 21. Recovery after temporary detection loss
def test_recovery_production_settings():

    counter = BidirectionalCounter(
        (0, 100),
        (1279, 100),
        tolerance=15,
        confirmation_frames=2,
        smoothing_alpha=0.65,
        min_track_age=2,
        max_missing_frames=60
    )

    positions = [
        (1, 50),
        (2, 50),
        (35, 150),
        (36, 150),
        (37, 150)
    ]

    for frame, y in positions:

        counter.update(1, (500, y), frame)

    assert counter.in_count == 1


# 22. Newly detected person crossing quickly
def test_young_track_crossing():

    counter = BidirectionalCounter(
        (0, 100),
        (500, 100),
        min_track_age=3
    )

    for frame, y in enumerate(
        [50, 150, 150], 1
    ):

        counter.update(1, (250, y), frame)

    assert counter.in_count == 1