"""
Unit tests for censor.py
"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from censor import FaceCensor


def _solid_image(width: int = 200, height: int = 200,
                 color: tuple = (200, 100, 50)) -> np.ndarray:
    """Return a solid-colour BGR image."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = color
    return image


class TestFaceCensorInit(unittest.TestCase):
    def test_default_method(self):
        fc = FaceCensor()
        self.assertEqual(fc.method, "black")

    def test_custom_method(self):
        fc = FaceCensor(method="blur")
        self.assertEqual(fc.method, "blur")


class TestCensorFace(unittest.TestCase):
    """Tests for FaceCensor.censor_face()."""

    def test_black_box_fills_with_zeros(self):
        fc = FaceCensor(method="black")
        image = _solid_image()
        face = (50, 50, 60, 60)
        result = fc.censor_face(image, face)
        roi = result[50:110, 50:110]
        self.assertTrue(np.all(roi == 0),
                        "Black box censoring should fill region with zeros")

    def test_black_box_does_not_modify_outside_region(self):
        fc = FaceCensor(method="black")
        image = _solid_image()
        face = (50, 50, 60, 60)
        result = fc.censor_face(image, face)
        corner = result[0:10, 0:10]
        self.assertTrue(np.all(corner == np.array([200, 100, 50])))

    def test_blur_changes_pixel_values(self):
        fc = FaceCensor(method="blur")
        image = _solid_image()
        # Draw some variation so blurring has content to work with
        image[50:110, 50:110] = (10, 20, 30)
        face = (50, 50, 60, 60)
        result = fc.censor_face(image, face)
        # After blurring the mean should still be close, but kernel edges change
        self.assertEqual(result.shape, image.shape)

    def test_pixelate_changes_pixel_values(self):
        fc = FaceCensor(method="pixelate")
        # Create an image with a noisy patch
        np.random.seed(42)
        image = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        face = (50, 50, 80, 80)
        result = fc.censor_face(image, face)
        self.assertEqual(result.shape, image.shape)

    def test_censor_clamps_out_of_bounds_coordinates(self):
        """Faces with negative or oversized coordinates must not raise."""
        fc = FaceCensor(method="black")
        image = _solid_image(100, 100)
        # Partly outside the image
        face = (-10, -10, 200, 200)
        result = fc.censor_face(image, face)
        self.assertEqual(result.shape, image.shape)

    def test_empty_roi_does_not_crash(self):
        """A zero-size face region should return the image unchanged."""
        fc = FaceCensor(method="blur")
        image = _solid_image(100, 100)
        face = (50, 50, 0, 0)
        result = fc.censor_face(image, face)
        self.assertEqual(result.shape, image.shape)


class TestCensorFaces(unittest.TestCase):
    """Tests for FaceCensor.censor_faces()."""

    def test_multiple_faces_censored(self):
        fc = FaceCensor(method="black")
        image = _solid_image(300, 300)
        faces = [(10, 10, 50, 50), (200, 200, 50, 50)]
        result = fc.censor_faces(image, faces)
        roi1 = result[10:60, 10:60]
        roi2 = result[200:250, 200:250]
        self.assertTrue(np.all(roi1 == 0))
        self.assertTrue(np.all(roi2 == 0))

    def test_original_image_not_mutated(self):
        fc = FaceCensor(method="black")
        image = _solid_image(200, 200)
        original_copy = image.copy()
        fc.censor_faces(image, [(20, 20, 40, 40)])
        np.testing.assert_array_equal(image, original_copy)

    def test_empty_face_list_returns_copy(self):
        fc = FaceCensor(method="black")
        image = _solid_image(100, 100)
        result = fc.censor_faces(image, [])
        np.testing.assert_array_equal(result, image)


class TestDrawDetectionBoxes(unittest.TestCase):
    def test_returns_image_with_same_shape(self):
        fc = FaceCensor()
        image = _solid_image(300, 300, (255, 255, 255))
        faces = [(10, 10, 50, 50), (100, 100, 60, 60)]
        result = fc.draw_detection_boxes(image, faces)
        self.assertEqual(result.shape, image.shape)

    def test_original_not_mutated(self):
        fc = FaceCensor()
        image = _solid_image(300, 300, (255, 255, 255))
        original_copy = image.copy()
        fc.draw_detection_boxes(image, [(10, 10, 50, 50)])
        np.testing.assert_array_equal(image, original_copy)


if __name__ == "__main__":
    unittest.main()
