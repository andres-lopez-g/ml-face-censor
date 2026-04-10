"""
Unit tests for main.py  (FaceCensorApp and video processing)
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from main import FaceCensorApp, SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS


def _make_image(width: int = 100, height: int = 100) -> np.ndarray:
    return np.full((height, width, 3), 128, dtype=np.uint8)


class TestFaceCensorAppInit(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        # Use side_effect so a fresh mock is created for each instantiation
        patcher = patch(
            'main.FeedbackSystem',
            side_effect=lambda *a, **kw: _make_mock_feedback_system()
        )
        self.mock_fs = patcher.start()
        self.addCleanup(patcher.stop)

    def test_creates_detector_with_learned_params(self):
        """FaceDetector should receive the exact values from get_learned_parameters()."""
        with patch('main.FaceDetector') as MockDetector:
            MockDetector.return_value = MagicMock()
            app = FaceCensorApp()
            call_kwargs = MockDetector.call_args[1]
            self.assertIn('scale_factor', call_kwargs)
            self.assertIn('min_neighbors', call_kwargs)
            # Verify the actual values match what the feedback system provides
            self.assertAlmostEqual(call_kwargs['scale_factor'], 1.1)
            self.assertEqual(call_kwargs['min_neighbors'], 5)

    def test_default_censor_method(self):
        with patch('main.FaceDetector', return_value=MagicMock()), \
             patch('main.FaceCensor') as MockCensor:
            MockCensor.return_value = MagicMock()
            app = FaceCensorApp()
            MockCensor.assert_called_once_with(method='black')

    def test_custom_censor_method(self):
        with patch('main.FaceDetector', return_value=MagicMock()), \
             patch('main.FaceCensor') as MockCensor:
            MockCensor.return_value = MagicMock()
            FaceCensorApp(censor_method='blur')
            MockCensor.assert_called_once_with(method='blur')


class TestProcessImage(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_process_image_produces_output_file(self):
        app = FaceCensorApp.__new__(FaceCensorApp)
        app.feedback = _make_mock_feedback_system()
        app.learned_params = app.feedback.get_learned_parameters()
        app.detector = MagicMock()
        app.detector.detect_faces.return_value = []
        app.detector.adjust_detection.side_effect = lambda face, adj: face
        app.censor = MagicMock()
        app.censor.censor_faces.return_value = _make_image()

        img_path = os.path.join(self.tmpdir.name, "input.png")
        cv2.imwrite(img_path, _make_image())

        out_path = os.path.join(self.tmpdir.name, "out.png")
        result = app.process_image(img_path, output_path=out_path)

        self.assertTrue(os.path.exists(out_path))
        self.assertEqual(result, out_path)

    def test_process_image_auto_generates_output_path(self):
        app = FaceCensorApp.__new__(FaceCensorApp)
        app.feedback = _make_mock_feedback_system()
        app.learned_params = app.feedback.get_learned_parameters()
        app.detector = MagicMock()
        app.detector.detect_faces.return_value = []
        app.detector.adjust_detection.side_effect = lambda face, adj: face
        app.censor = MagicMock()
        app.censor.censor_faces.return_value = _make_image()

        img_path = os.path.join(self.tmpdir.name, "photo.png")
        cv2.imwrite(img_path, _make_image())

        result = app.process_image(img_path)
        expected = os.path.join(self.tmpdir.name, "photo_censored.png")
        self.assertEqual(result, expected)
        self.assertTrue(os.path.exists(result))

    def test_process_image_missing_file_raises(self):
        app = FaceCensorApp.__new__(FaceCensorApp)
        app.feedback = _make_mock_feedback_system()
        app.learned_params = app.feedback.get_learned_parameters()
        app.detector = MagicMock()
        app.censor = MagicMock()

        with self.assertRaises(FileNotFoundError):
            app.process_image("/tmp/no_such_file_xyz.jpg")


class TestProcessFolder(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_processes_supported_formats(self):
        """process_folder should pick up all supported image extensions."""
        # Create dummy PNG and JPG files
        for name in ("a.png", "b.jpg", "c.bmp"):
            cv2.imwrite(os.path.join(self.tmpdir.name, name), _make_image())

        app = FaceCensorApp.__new__(FaceCensorApp)
        app.feedback = _make_mock_feedback_system()
        app.learned_params = app.feedback.get_learned_parameters()
        app.detector = MagicMock()
        app.detector.detect_faces.return_value = []
        app.detector.adjust_detection.side_effect = lambda face, adj: face
        app.censor = MagicMock()
        app.censor.censor_faces.return_value = _make_image()

        out_dir = os.path.join(self.tmpdir.name, "out")
        app.process_folder(self.tmpdir.name, output_folder=out_dir)

        censored_files = list(Path(out_dir).iterdir())
        self.assertEqual(len(censored_files), 3)

    def test_error_in_one_file_does_not_abort_batch(self):
        """A bad file should be skipped, not crash the whole batch."""
        good_img = os.path.join(self.tmpdir.name, "good.png")
        cv2.imwrite(good_img, _make_image())

        bad_img = os.path.join(self.tmpdir.name, "bad.png")
        with open(bad_img, "wb") as f:
            f.write(b"not image data")

        app = FaceCensorApp.__new__(FaceCensorApp)
        app.feedback = _make_mock_feedback_system()
        app.learned_params = app.feedback.get_learned_parameters()
        app.detector = MagicMock()
        app.detector.detect_faces.return_value = []
        app.detector.adjust_detection.side_effect = lambda face, adj: face
        app.censor = MagicMock()
        app.censor.censor_faces.return_value = _make_image()

        out_dir = os.path.join(self.tmpdir.name, "out")
        # Should not raise
        app.process_folder(self.tmpdir.name, output_folder=out_dir)


class TestProcessVideo(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _make_app(self):
        app = FaceCensorApp.__new__(FaceCensorApp)
        app.feedback = _make_mock_feedback_system()
        app.learned_params = app.feedback.get_learned_parameters()
        app.detector = MagicMock()
        app.detector.detect_faces.return_value = []
        app.detector.adjust_detection.side_effect = lambda face, adj: face
        app.censor = MagicMock()
        app.censor.censor_faces.side_effect = lambda img, faces: img.copy()
        return app

    def _write_test_video(self, path: str, num_frames: int = 5):
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(path, fourcc, 10.0, (80, 60))
        for _ in range(num_frames):
            out.write(_make_image(80, 60))
        out.release()

    def test_process_video_creates_output(self):
        in_path = os.path.join(self.tmpdir.name, "test.mp4")
        out_path = os.path.join(self.tmpdir.name, "test_censored.mp4")
        self._write_test_video(in_path, num_frames=3)

        app = self._make_app()
        result = app.process_video(in_path, output_path=out_path)
        self.assertEqual(result, out_path)
        self.assertTrue(os.path.exists(out_path))

    def test_process_video_auto_generates_output_path(self):
        in_path = os.path.join(self.tmpdir.name, "clip.mp4")
        self._write_test_video(in_path, num_frames=2)

        app = self._make_app()
        result = app.process_video(in_path)
        expected = os.path.join(self.tmpdir.name, "clip_censored.mp4")
        self.assertEqual(result, expected)

    def test_process_video_missing_file_raises(self):
        app = self._make_app()
        with self.assertRaises(FileNotFoundError):
            app.process_video("/tmp/no_such_video_xyz.mp4")


class TestProcessRealtime(unittest.TestCase):
    def _make_app(self):
        app = FaceCensorApp.__new__(FaceCensorApp)
        app.feedback = _make_mock_feedback_system()
        app.learned_params = app.feedback.get_learned_parameters()
        app.detector = MagicMock()
        app.detector.detect_faces.return_value = []
        app.detector.adjust_detection.side_effect = lambda face, adj: face
        app.censor = MagicMock()
        app.censor.censor_faces.side_effect = lambda img, faces: img.copy()
        return app

    @patch('main.cv2.destroyAllWindows')
    @patch('main.cv2.imshow')
    @patch('main.cv2.waitKey', return_value=ord('q'))
    @patch('main.cv2.VideoCapture')
    def test_realtime_runs_and_releases_capture(self, mock_capture_cls, _wait,
                                                _imshow, _destroy):
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = True
        mock_capture.read.return_value = (True, _make_image(80, 60))
        mock_capture_cls.return_value = mock_capture

        app = self._make_app()
        app.process_realtime(camera_index=0, detect_every_n_frames=1, resize_width=0)

        mock_capture.release.assert_called_once()

    @patch('main.cv2.VideoCapture')
    def test_realtime_camera_open_failure_raises(self, mock_capture_cls):
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = False
        mock_capture_cls.return_value = mock_capture

        app = self._make_app()
        with self.assertRaises(OSError):
            app.process_realtime(camera_index=99)


class TestSupportedExtensions(unittest.TestCase):
    def test_image_extensions_include_webp(self):
        self.assertIn('.webp', SUPPORTED_IMAGE_EXTENSIONS)

    def test_image_extensions_include_tiff(self):
        self.assertIn('.tiff', SUPPORTED_IMAGE_EXTENSIONS)

    def test_video_extensions_exist(self):
        self.assertTrue(len(SUPPORTED_VIDEO_EXTENSIONS) > 0)
        self.assertIn('.mp4', SUPPORTED_VIDEO_EXTENSIONS)


# ─── helpers ────────────────────────────────────────────────────────────────

def _make_mock_feedback_system():
    fs = MagicMock()
    fs.get_learned_parameters.return_value = {
        "scale_factor": 1.1,
        "min_neighbors": 5,
        "min_size": 30,
        "box_scale": 1.0,
        "offset_x": 0,
        "offset_y": 0,
        "confidence_threshold": 0.5,
    }
    fs.get_statistics.return_value = {
        "total_feedback": 0,
        "correct_detections": 0,
        "incorrect_detections": 0,
        "false_positives": 0,
        "missed_detections": 0,
        "accuracy": 0.0,
    }
    return fs


if __name__ == "__main__":
    unittest.main()
