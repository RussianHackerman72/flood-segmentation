"""Image and mask must receive exactly the same spatial transform."""

import numpy as np

from src.data.transforms import build_eval_transforms, build_train_transforms


def _marked_pair(size=16, channels=6, row=3, col=11):
    image = np.zeros((size, size, channels), dtype=np.float32)
    mask = np.zeros((size, size), dtype=np.int16)
    image[row, col, :] = 1.0
    mask[row, col] = 1
    mask[0, :] = -1  # a NoData stripe must keep its value through the transform
    image[0, :, 0] = -5.0
    return image, mask


def test_marker_stays_aligned_over_many_draws():
    transform = build_train_transforms({"seed": 123, "data": {"crop_size": None}})
    seen = set()
    for _ in range(50):
        image, mask = _marked_pair()
        out = transform(image=image, mask=mask)
        img, msk = out["image"], out["mask"]
        img_pos = np.unravel_index(np.argmax(img[..., 0] == 1.0), img.shape[:2])
        mask_pos = np.unravel_index(np.argmax(msk == 1), msk.shape)
        assert img_pos == mask_pos
        assert np.all(img[..., 1:].max(axis=-1)[msk == 1] == 1.0)  # every channel moved together
        np.testing.assert_array_equal(msk == -1, img[..., 0] == -5.0)  # NoData stripe aligned too
        assert set(np.unique(msk)) <= {-1, 0, 1}
        seen.add(img_pos)
    assert len(seen) > 1  # augmentation actually does something


def test_crop_keeps_alignment():
    transform = build_train_transforms({"seed": 0, "data": {"crop_size": 8}})
    for _ in range(30):
        image, mask = _marked_pair()
        out = transform(image=image, mask=mask)
        assert out["image"].shape == (8, 8, 6) and out["mask"].shape == (8, 8)
        np.testing.assert_array_equal(out["mask"] == 1, out["image"][..., 0] == 1.0)


def test_eval_has_no_augmentation():
    assert build_eval_transforms({"data": {}}) is None
