import numpy as np

from pact_gbm.evaluation.explainability import map_to_volume


def test_explanation_support_mapping():
    maps = np.ones((16, 4, 224, 224), np.float32)
    meta = {"bbox_low": [2, 3, 0], "bbox_high": [8, 9, 20], "ras_shape": [10, 12, 20],
            "padding": [0, 0, 0, 0], "z_coordinates_voxel": list(range(2, 18))}
    restored, support = map_to_volume(maps, meta)
    assert restored.shape == (10, 12, 20)
    assert support.sum() == 6*6*16
    np.testing.assert_array_equal(restored[support], 1)
    assert not support[:, :, 0].any()
