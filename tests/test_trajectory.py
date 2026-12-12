import pytest

from src.trajectory import TrajectoryStabilizer


@pytest.fixture
def stabilizer():

    return TrajectoryStabilizer(

        history_size=5,

        max_jump=45,

        max_missing_frames=60,

        recovery_frames=3
    )


def test_initial_position(stabilizer):

    result = stabilizer.update(
        1, (100, 200), 1
    )

    assert result == (100, 200)


def test_normal_movement(stabilizer):

    stabilizer.update(1, (100, 200), 1)

    result = stabilizer.update(
        1, (110, 210), 2
    )

    assert result == (105, 205)


def test_reject_unrealistic_jump(stabilizer):

    stabilizer.update(1, (100, 200), 1)

    result = stabilizer.update(
        1, (110, 50), 2
    )

    assert result is None

    assert stabilizer.rejected_count == 1


def test_recover_after_single_jump(stabilizer):

    stabilizer.update(1, (100, 200), 1)

    stabilizer.update(1, (110, 50), 2)

    result = stabilizer.update(
        1, (120, 205), 3
    )

    assert result is not None


def test_independent_tracking_ids(stabilizer):

    stabilizer.update(1, (100, 200), 1)

    stabilizer.update(2, (500, 600), 1)

    assert len(stabilizer.states) == 2

    assert (
        stabilizer.states[1].last_point
        == (100, 200)
    )

    assert (
        stabilizer.states[2].last_point
        == (500, 600)
    )


def test_median_filter(stabilizer):

    positions = [

        (100, 200),

        (110, 201),

        (120, 230),

        (130, 202),

        (140, 203)
    ]

    for frame, point in enumerate(positions, 1):

        result = stabilizer.update(
            1, point, frame
        )

    assert result == (120, 202)


def test_duplicate_frame(stabilizer):

    stabilizer.update(1, (100, 200), 1)

    result = stabilizer.update(
        1, (110, 210), 1
    )

    assert result is None


def test_expired_track(stabilizer):

    stabilizer.update(1, (100, 200), 1)

    stabilizer.cleanup(100)

    assert len(stabilizer.states) == 0


def test_reset(stabilizer):

    stabilizer.update(1, (100, 200), 1)

    stabilizer.reset()

    assert len(stabilizer.states) == 0

    assert stabilizer.rejected_count == 0


def test_reinitialize_after_repeated_jumps(stabilizer):

    stabilizer.update(1, (100, 200), 1)

    stabilizer.update(1, (500, 500), 2)

    stabilizer.update(1, (505, 505), 3)

    stabilizer.update(1, (510, 510), 4)

    assert (
        stabilizer.states[1].last_point
        == (510, 510)
    )

    result = stabilizer.update(
        1, (515, 515), 5
    )

    assert result is not None