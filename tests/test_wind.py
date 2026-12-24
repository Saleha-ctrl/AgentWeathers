import numpy as np
import pytest

from src.utils.wind import circular_error, degrees_to_compass, direction_to_sincos, sincos_to_direction


@pytest.mark.parametrize("deg", [0, 1, 45, 90, 135, 180, 225, 270, 315, 359.5])
def test_roundtrip(deg):
    s, c = direction_to_sincos(deg)
    assert sincos_to_direction(s, c) == pytest.approx(deg, abs=1e-9) or abs(sincos_to_direction(s, c) - deg) % 360 < 1e-9


def test_output_is_in_0_360():
    out = sincos_to_direction(np.array([-0.5, 0.0, 0.3]), np.array([-0.5, -1.0, 0.9]))
    assert ((out >= 0) & (out < 360)).all()


def test_cardinal_directions():
    assert sincos_to_direction(1, 0) == 90 and sincos_to_direction(0, -1) == 180 and sincos_to_direction(-1, 0) == 270


def test_circular_error_wraps():
    assert circular_error(350, 10) == 20 and circular_error(10, 350) == 20
    assert circular_error(0, 180) == 180 and circular_error(90, 90) == 0


def test_compass():
    assert degrees_to_compass(0) == "N" and degrees_to_compass(359) == "N" and degrees_to_compass(90) == "E"
    assert degrees_to_compass(225) == "SW"
