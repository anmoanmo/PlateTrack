import unittest

import numpy as np

from ai_engine.plate_align import is_plate_like_image


class PlateAlignTests(unittest.TestCase):
    def test_compact_plate_crop_is_plate_like(self):
        image = np.zeros((80, 240, 3), dtype=np.uint8)

        self.assertTrue(is_plate_like_image(image))

    def test_large_wide_scene_is_not_treated_as_plate_crop(self):
        image = np.zeros((1836, 4080, 3), dtype=np.uint8)

        self.assertFalse(is_plate_like_image(image))


if __name__ == "__main__":
    unittest.main()
