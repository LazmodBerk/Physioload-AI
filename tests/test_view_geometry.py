import numpy as np
import pytest
from physioload.view_geometry import torso_view_deviation


def torso(deg=0):
    angle = np.deg2rad(deg)
    lateral = np.array([np.cos(angle), 0, np.sin(angle)])
    center = np.array([0, 0, 5.0])
    up = np.array([0, 1., 0])
    return np.array([center + up - lateral / 2, center + up + lateral / 2,
                     center - up - lateral / 2, center - up + lateral / 2])


@pytest.mark.parametrize('deg', [0, 15, 45, 90])
def test_front_back(deg):
    for label in ('front', 'back'):
        assert torso_view_deviation(torso(deg), label) == pytest.approx(deg, abs=1e-6)
    assert torso_view_deviation(torso(deg), 'side') == pytest.approx(90 - deg, abs=1e-6)


def test_scale_and_side_invariance():
    p = torso(35)
    assert torso_view_deviation(p * 1000, 'front') == pytest.approx(35)
    assert torso_view_deviation(p[[1, 0, 3, 2]], 'front') == pytest.approx(35)


def test_invalid():
    with pytest.raises(ValueError):
        torso_view_deviation(torso(), 'oblique')
    with pytest.raises(ValueError):
        torso_view_deviation(np.zeros((4, 3)), 'front')
    p = torso()
    p[0] = np.nan
    with pytest.raises(ValueError):
        torso_view_deviation(p, 'front')
    with pytest.raises(ValueError):
        torso_view_deviation(np.ones((4, 3)), 'front')
