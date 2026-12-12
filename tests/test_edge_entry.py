import pytest

from src.counter import BidirectionalCounter


@pytest.fixture
def counter():

    return BidirectionalCounter(

        line_start=(0, 100),

        line_end=(1279, 100),

        tolerance=21,

        frame_width=1280,

        edge_margin=51,

        edge_confirmation_frames=5,

        initial_confirmation_frames=2,

        confirmation_frames=2,

        smoothing_alpha=0.65,

        min_track_age=2,

        max_missing_frames=60
    )


def feed(counter, positions, track_id=1):

    for frame, point in enumerate(positions, 1):

        counter.update(
            track_id,
            point,
            frame
        )


# 1. Left entry within neutral zone
def test_left_entry_inside_boundary(counter):

    feed(counter, [

        (0, 100),
        (15, 105),
        (30, 110),
        (45, 95),
        (60, 108),
        (90, 100),
        (120, 105),
        (150, 110)

    ])

    assert counter.get_counts()["total"] == 0


# 2. Right entry within neutral zone
def test_right_entry_inside_boundary(counter):

    feed(counter, [

        (1279, 100),
        (1260, 110),
        (1240, 90),
        (1220, 105),
        (1200, 100),
        (1180, 110)

    ])

    assert counter.get_counts()["total"] == 0


# 3. Appears inside boundary and leaves
def test_neutral_to_outside(counter):

    feed(counter, [

        (0, 100),
        (20, 105),
        (40, 110),
        (60, 130),
        (80, 145),
        (100, 150),
        (120, 155),
        (140, 160),
        (160, 160)

    ])

    assert counter.get_counts()["total"] == 0


# 4. Temporary bounding-box instability
def test_edge_position_instability(counter):

    feed(counter, [

        (0, 65),
        (10, 60),
        (20, 135),
        (30, 140),
        (40, 100),
        (50, 105),
        (60, 110),
        (80, 105)

    ])

    assert counter.get_counts()["total"] == 0


# 5. Genuine crossing near left edge
def test_valid_left_edge_crossing(counter):

    feed(counter, [

        (15, 50),
        (15, 50),
        (15, 50),
        (15, 50),
        (15, 50),
        (15, 90),
        (15, 130),
        (15, 150),
        (15, 160),
        (15, 170)

    ])

    assert counter.in_count == 1


# 6. Genuine shallow diagonal crossing
def test_diagonal_crossing(counter):

    feed(counter, [

        (100, 50),
        (130, 50),
        (160, 60),
        (200, 80),
        (240, 100),
        (280, 120),
        (320, 140),
        (360, 150),
        (400, 160)

    ])

    assert counter.in_count == 1


# 7. Multiple people crossing together
def test_simultaneous_crossings(counter):

    positions = [

        50, 50, 50,
        90, 130, 150, 160

    ]

    for frame, y in enumerate(positions, 1):

        counter.update(1, (300, y), frame)

        counter.update(2, (600, y), frame)

    assert counter.in_count == 2


# 8. Turning back inside boundary
def test_turnback_inside_boundary(counter):

    feed(counter, [

        (300, 50),
        (300, 50),
        (300, 75),
        (300, 100),
        (300, 110),
        (300, 90),
        (300, 60),
        (300, 50)

    ])

    assert counter.get_counts()["total"] == 0


# 9. Side entrant later genuinely crosses
def test_side_entry_then_crossing(counter):

    feed(counter, [

        (0, 100),
        (20, 100),
        (40, 140),
        (60, 150),
        (80, 150),
        (100, 150),
        (120, 150),
        (140, 150),
        (160, 150),
        (180, 100),
        (200, 60),
        (220, 50),
        (240, 40)

    ])

    assert counter.out_count == 1
    assert counter.in_count == 0