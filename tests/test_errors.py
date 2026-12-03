import numpy as np

from incident_detection.evaluation.errors import crop_around, crop_montage


def test_crop_around_stays_inside_the_frame() -> None:
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    crop = crop_around(image, np.array([950, 530, 960, 540]), size=100)
    assert crop.shape == (100, 100, 3)


def test_crop_montage_pads_the_last_row() -> None:
    crops = [np.full((10, 10, 3), i, dtype=np.uint8) for i in range(7)]
    montage = crop_montage(crops, columns=3)
    assert montage.shape == (30, 30, 3)
    assert montage[25, 25].sum() == 0  # padding tile
