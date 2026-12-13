import pytest

from src.motion_validator import MotionValidator


@pytest.fixture
def validator():
    return MotionValidator(
        min_displacement=30,
        min_consistency=0.65,
        min_observations=5
    )


def test_valid_positive_crossing(validator):
    result = validator.validate(
        [-40, -25, -10, 10, 25, 40], 1
    )
    assert result.valid


def test_valid_negative_crossing(validator):
    result = validator.validate(
        [40, 25, 10, -10, -25, -40], -1
    )
    assert result.valid


def test_insufficient_movement(validator):
    result = validator.validate(
        [-5, -2, 0, 3, 5], 1
    )
    assert not result.valid


def test_unstable_movement(validator):
    result = validator.validate(
        [-20, 20, -20, 20, -20, 20], 1
    )
    assert not result.valid


def test_insufficient_observations(validator):
    result = validator.validate(
        [-40, 40], 1
    )
    assert not result.valid


def test_small_backward_movement(validator):
    result = validator.validate(
        [-40, -20, -25, 0, 20, 40], 1
    )
    assert result.valid


def test_stationary_person(validator):
    result = validator.validate(
        [10, 10, 10, 10, 10], 1
    )
    assert not result.valid


def test_wrong_direction(validator):
    result = validator.validate(
        [-40, -20, 0, 20, 40], -1
    )
    assert not result.valid


def test_invalid_direction(validator):
    with pytest.raises(ValueError):
        validator.validate(
            [-40, -20, 0, 20, 40], 0
        )