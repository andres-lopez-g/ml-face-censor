"""
Unit tests for face_detector.py
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

# Ensure the project root is on the path when running tests directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from face_detector import FaceDetector, load_image, save_image


def _make_blank_image(width: int = 200, height: int = 200) -> np.ndarray:
    """Return a plain grey BGR image."""
    return np.full((height, width, 3), 128, dtype=np.uint8)


class TestFaceDetectorInit(unittest.TestCase):
    """Tests for FaceDetector initialisation."""

    def test_defaults(self):
        det = FaceDetector()
        self.assertFalse(det.use_dnn)
        self.assertAlmostEqual(det.confidence_threshold, 0.5)
        self.assertAlmostEqual(det.scale_factor, 1.1)
        self.assertEqual(det.min_neighbors, 5)
        self.assertEqual(det.min_size, 30)

    def test_custom_params_stored(self):
        det = FaceDetector(scale_factor=1.2, min_neighbors=7, min_size=40)
        self.assertAlmostEqual(det.scale_factor, 1.2)
        self.assertEqual(det.min_neighbors, 7)
        self.assertEqual(det.min_size, 40)

    def test_scale_factor_clamped_below_minimum(self):
        """scale_factor must be at least 1.01 to be a valid Haar parameter."""
        det = FaceDetector(scale_factor=0.5)
        self.assertGreaterEqual(det.scale_factor, 1.01)

    def test_min_neighbors_clamped(self):
        det = FaceDetector(min_neighbors=0)
        self.assertGreaterEqual(det.min_neighbors, 1)

    def test_min_size_clamped(self):
        det = FaceDetector(min_size=5)
        self.assertGreaterEqual(det.min_size, 10)

    def test_dnn_falls_back_without_model_files(self):
        """Requesting DNN should silently fall back to Haar when model files
        are absent (standard CI environment)."""
        det = FaceDetector(use_dnn=True)
        # After _load_dnn_model() fails to find files use_dnn is set False
        self.assertFalse(det.use_dnn)
        self.assertIsNone(det.net)


class TestDetectFaces(unittest.TestCase):
    """Tests for detect_faces() on synthetic images."""

    def setUp(self):
        self.detector = FaceDetector()

    def test_blank_image_returns_empty_list(self):
        image = _make_blank_image()
        faces = self.detector.detect_faces(image)
        self.assertIsInstance(faces, list)
        self.assertEqual(faces, [])

    def test_returns_list_of_tuples(self):
        image = _make_blank_image()
        faces = self.detector.detect_faces(image)
        for face in faces:
            self.assertIsInstance(face, tuple)
            self.assertEqual(len(face), 4)


class TestAdjustDetection(unittest.TestCase):
    """Tests for FaceDetector.adjust_detection()."""

    def setUp(self):
        self.detector = FaceDetector()

    def test_identity_adjustment(self):
        face = (10, 20, 50, 60)
        result = self.detector.adjust_detection(face, {'scale': 1.0, 'offset_x': 0, 'offset_y': 0})
        self.assertEqual(result, face)

    def test_scale_doubles_dimensions(self):
        face = (10, 20, 50, 60)
        result = self.detector.adjust_detection(face, {'scale': 2.0, 'offset_x': 0, 'offset_y': 0})
        _x, _y, w, h = result
        self.assertEqual(w, 100)
        self.assertEqual(h, 120)

    def test_offset_shifts_position(self):
        face = (10, 20, 50, 60)
        result = self.detector.adjust_detection(face, {'scale': 1.0, 'offset_x': 5, 'offset_y': -5})
        x, y, w, h = result
        self.assertEqual(w, 50)
        self.assertEqual(h, 60)
        self.assertEqual(x, 15)
        self.assertEqual(y, 15)

    def test_missing_keys_use_defaults(self):
        """adjust_detection should work even if adjustment dict has missing keys."""
        face = (10, 20, 50, 60)
        result = self.detector.adjust_detection(face, {})
        self.assertEqual(result, face)


class TestLoadSaveImage(unittest.TestCase):
    """Tests for the load_image and save_image helper functions."""

    def test_load_nonexistent_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            load_image("/tmp/definitely_does_not_exist_abc123.jpg")

    def test_load_invalid_data_raises_value_error(self):
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(b"not image data")
            fname = f.name
        try:
            with self.assertRaises(ValueError):
                load_image(fname)
        finally:
            os.unlink(fname)

    def test_save_and_reload(self):
        image = _make_blank_image(100, 80)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test_out.png")
            save_image(image, path)
            loaded = load_image(path)
        self.assertEqual(loaded.shape, image.shape)

    def test_save_creates_parent_directories(self):
        image = _make_blank_image(50, 50)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "subdir", "nested", "test.png")
            save_image(image, path)
            self.assertTrue(os.path.exists(path))


class TestLearnedParametersIntegration(unittest.TestCase):
    """
    Regression tests ensuring that learned parameters are actually wired
    into the Haar Cascade detection call.
    """

    def test_learned_scale_factor_applied(self):
        """A detector built with a very large scale_factor should use it."""
        det = FaceDetector(scale_factor=1.5)
        self.assertAlmostEqual(det.scale_factor, 1.5)
        # Running on a blank image to confirm it doesn't raise
        image = _make_blank_image(300, 300)
        result = det.detect_faces(image)
        self.assertIsInstance(result, list)

    def test_learned_min_neighbors_applied(self):
        det = FaceDetector(min_neighbors=8)
        self.assertEqual(det.min_neighbors, 8)
        image = _make_blank_image(300, 300)
        result = det.detect_faces(image)
        self.assertIsInstance(result, list)


if __name__ == "__main__":
    unittest.main()
