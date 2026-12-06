import numpy as np

from physioload.static_selection import (
    POSTURE_LANDMARKS,
    cluster_posture_descriptors,
    normalized_posture_descriptor,
)


def test_posture_descriptor_is_translation_and_scale_invariant():
    sequence = np.arange(len(POSTURE_LANDMARKS))
    points = np.column_stack((sequence, sequence**2))
    observed = np.ones(len(POSTURE_LANDMARKS), dtype=bool)
    first = normalized_posture_descriptor(points, observed, POSTURE_LANDMARKS)
    transformed = points * 3.5 + np.array([120.0, -40.0])
    second = normalized_posture_descriptor(
        transformed, observed, POSTURE_LANDMARKS
    )
    np.testing.assert_allclose(first, second)


def test_posture_groups_are_deterministic_and_nonempty():
    rng = np.random.default_rng(42)
    descriptors = np.vstack([
        rng.normal(-4.0, 0.05, size=(5, 10)),
        rng.normal(0.0, 0.05, size=(5, 10)),
        rng.normal(4.0, 0.05, size=(5, 10)),
    ])
    first = cluster_posture_descriptors(descriptors, groups=3, seed=42)
    second = cluster_posture_descriptors(descriptors, groups=3, seed=42)
    np.testing.assert_array_equal(first, second)
    assert set(first) == {1, 2, 3}
    assert min(np.bincount(first)[1:]) >= 2
