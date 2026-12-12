from src.identity_manager import IdentityManager


def person(track_id, x, y):
    return {
        "track_id": track_id,
        "foot_point": (x, y)
    }


def test_new_identity():
    manager = IdentityManager()

    result = manager.update(
        [person(10, 100, 100)],
        1
    )

    assert result[0]["track_id"] == 1
    assert result[0]["raw_track_id"] == 10


def test_same_id_preserved():
    manager = IdentityManager()

    first = manager.update(
        [person(10, 100, 100)],
        1
    )

    second = manager.update(
        [person(10, 105, 105)],
        2
    )

    assert first[0]["track_id"] == second[0]["track_id"]


def test_recover_changed_id():
    manager = IdentityManager()

    for frame in range(1, 5):
        result = manager.update(
            [person(10, 100, 100 + frame * 5)],
            frame
        )

    original = result[0]["track_id"]

    manager.update([], 5)

    result = manager.update(
        [person(99, 100, 130)],
        6
    )

    assert result[0]["track_id"] == original
    assert manager.recovered_count == 1


def test_distant_person_not_merged():
    manager = IdentityManager()

    for frame in range(1, 5):
        manager.update(
            [person(10, 100, 100)],
            frame
        )

    result = manager.update(
        [person(99, 500, 500)],
        5
    )

    assert result[0]["track_id"] != 1


def test_two_active_people_remain_separate():
    manager = IdentityManager()

    result = manager.update(
        [
            person(10, 100, 100),
            person(20, 105, 105)
        ],
        1
    )

    assert result[0]["track_id"] != result[1]["track_id"]


def test_expired_identity_not_recovered():
    manager = IdentityManager(max_gap=8)

    for frame in range(1, 5):
        manager.update(
            [person(10, 100, 100)],
            frame
        )

    result = manager.update(
        [person(99, 100, 100)],
        20
    )

    assert result[0]["track_id"] != 1


def test_ambiguous_match_rejected():
    manager = IdentityManager()

    for frame in range(1, 5):
        manager.update(
            [
                person(10, 100, 100),
                person(20, 110, 100)
            ],
            frame
        )

    result = manager.update(
        [person(99, 105, 100)],
        5
    )

    assert result[0]["track_id"] not in (1, 2)
    assert manager.recovered_count == 0


def test_short_track_not_recovered():
    manager = IdentityManager()

    manager.update(
        [person(10, 100, 100)],
        1
    )

    result = manager.update(
        [person(99, 101, 101)],
        2
    )

    assert result[0]["track_id"] != 1


def test_reset():
    manager = IdentityManager()

    manager.update(
        [person(10, 100, 100)],
        1
    )

    manager.reset()

    assert manager.states == {}
    assert manager.raw_to_identity == {}
    assert manager.recovered_count == 0
    assert manager.next_identity == 1