"""
Unit tests for feedback_system.py
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from feedback_system import FeedbackSystem


class TestFeedbackSystemInit(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.fs = FeedbackSystem(data_dir=self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_default_parameters_present(self):
        params = self.fs.get_learned_parameters()
        expected_keys = {
            "scale_factor", "min_neighbors", "min_size",
            "box_scale", "offset_x", "offset_y", "confidence_threshold"
        }
        self.assertEqual(set(params.keys()), expected_keys)

    def test_feedback_history_starts_empty(self):
        self.assertEqual(len(self.fs.feedback_history), 0)

    def test_data_dir_created(self):
        inner = tempfile.mkdtemp()
        # Remove it so FeedbackSystem must create it
        shutil.rmtree(inner)
        fs = FeedbackSystem(data_dir=inner)
        self.assertTrue(os.path.isdir(inner))
        shutil.rmtree(inner)


class TestRecordFeedback(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.fs = FeedbackSystem(data_dir=self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_record_correct_detection(self):
        self.fs.record_feedback("img.jpg", 0, (10, 20, 50, 50), is_correct=True)
        self.assertEqual(len(self.fs.feedback_history), 1)
        self.assertTrue(self.fs.feedback_history[0]["is_correct"])

    def test_record_incorrect_detection(self):
        self.fs.record_feedback("img.jpg", 0, (10, 20, 50, 50),
                                is_correct=False,
                                corrected_box=(12, 22, 48, 48))
        entry = self.fs.feedback_history[0]
        self.assertFalse(entry["is_correct"])
        self.assertEqual(entry["corrected_box"], (12, 22, 48, 48))

    def test_feedback_persisted_to_disk(self):
        self.fs.record_feedback("img.jpg", 0, (5, 5, 30, 30), is_correct=True)
        feedback_path = Path(self.tmpdir.name) / "feedback.json"
        self.assertTrue(feedback_path.exists())
        with open(feedback_path) as f:
            data = json.load(f)
        self.assertEqual(len(data), 1)


class TestRecordMissedFace(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.fs = FeedbackSystem(data_dir=self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_missed_detection_recorded(self):
        self.fs.record_missed_face("img.jpg", (10, 10, 40, 40))
        self.assertEqual(len(self.fs.feedback_history), 1)
        self.assertEqual(self.fs.feedback_history[0]["type"], "missed_detection")

    def test_sensitivity_increases_after_miss(self):
        original_neighbors = self.fs.learned_parameters["min_neighbors"]
        self.fs.record_missed_face("img.jpg", (10, 10, 40, 40))
        new_neighbors = self.fs.learned_parameters["min_neighbors"]
        self.assertLessEqual(new_neighbors, original_neighbors)


class TestRecordFalsePositive(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.fs = FeedbackSystem(data_dir=self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_false_positive_recorded(self):
        self.fs.record_false_positive("img.jpg", 0, (5, 5, 30, 30))
        self.assertEqual(len(self.fs.feedback_history), 1)
        self.assertEqual(self.fs.feedback_history[0]["type"], "false_positive")

    def test_sensitivity_decreases_after_false_positive(self):
        original_neighbors = self.fs.learned_parameters["min_neighbors"]
        self.fs.record_false_positive("img.jpg", 0, (5, 5, 30, 30))
        new_neighbors = self.fs.learned_parameters["min_neighbors"]
        self.assertGreaterEqual(new_neighbors, original_neighbors)


class TestGetStatistics(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.fs = FeedbackSystem(data_dir=self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_empty_statistics(self):
        stats = self.fs.get_statistics()
        self.assertEqual(stats["total_feedback"], 0)
        self.assertEqual(stats["accuracy"], 0.0)

    def test_accuracy_calculation(self):
        self.fs.record_feedback("a.jpg", 0, (0, 0, 10, 10), is_correct=True)
        self.fs.record_feedback("b.jpg", 0, (0, 0, 10, 10), is_correct=True)
        self.fs.record_feedback("c.jpg", 0, (0, 0, 10, 10), is_correct=False)
        stats = self.fs.get_statistics()
        self.assertEqual(stats["total_feedback"], 3)
        self.assertAlmostEqual(stats["accuracy"], 2 / 3)

    def test_statistics_keys_present(self):
        stats = self.fs.get_statistics()
        expected_keys = {
            "total_feedback", "correct_detections", "incorrect_detections",
            "false_positives", "missed_detections", "accuracy"
        }
        self.assertEqual(set(stats.keys()), expected_keys)


class TestResetParameters(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.fs = FeedbackSystem(data_dir=self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_reset_restores_defaults(self):
        defaults = self.fs._get_default_parameters()
        # Dirty the parameters
        self.fs.record_false_positive("img.jpg", 0, (5, 5, 30, 30))
        # Now reset
        self.fs.reset_parameters()
        params = self.fs.get_learned_parameters()
        self.assertEqual(params, defaults)


class TestExportFeedback(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.fs = FeedbackSystem(data_dir=self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_export_creates_valid_json(self):
        self.fs.record_feedback("img.jpg", 0, (10, 10, 40, 40), is_correct=True)
        export_path = Path(self.tmpdir.name) / "export.json"
        self.fs.export_feedback(str(export_path))
        with open(export_path) as f:
            data = json.load(f)
        self.assertIn("feedback_history", data)
        self.assertIn("learned_parameters", data)
        self.assertIn("statistics", data)


class TestParameterBounds(unittest.TestCase):
    """Ensure learning adjustments stay within sane bounds."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.fs = FeedbackSystem(data_dir=self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_min_neighbors_does_not_go_below_3(self):
        for _ in range(20):
            self.fs.record_missed_face("img.jpg", (10, 10, 40, 40))
        self.assertGreaterEqual(self.fs.learned_parameters["min_neighbors"], 3)

    def test_min_neighbors_does_not_exceed_10(self):
        for _ in range(20):
            self.fs.record_false_positive("img.jpg", 0, (5, 5, 30, 30))
        self.assertLessEqual(self.fs.learned_parameters["min_neighbors"], 10)

    def test_confidence_threshold_lower_bound(self):
        for _ in range(20):
            self.fs.record_missed_face("img.jpg", (10, 10, 40, 40))
        self.assertGreaterEqual(
            self.fs.learned_parameters["confidence_threshold"], 0.3
        )

    def test_confidence_threshold_upper_bound(self):
        for _ in range(20):
            self.fs.record_false_positive("img.jpg", 0, (5, 5, 30, 30))
        self.assertLessEqual(
            self.fs.learned_parameters["confidence_threshold"], 0.8
        )


if __name__ == "__main__":
    unittest.main()
