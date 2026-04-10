"""
Unit tests for web_app.py
"""

import base64
import io
import json
import sys
import time
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


def _make_image(width: int = 100, height: int = 80) -> np.ndarray:
    return np.full((height, width, 3), 128, dtype=np.uint8)


def _encode_png_bytes(image: np.ndarray) -> bytes:
    _, buf = cv2.imencode('.png', image)
    return buf.tobytes()


class TestWebAppDetect(unittest.TestCase):
    def setUp(self):
        import web_app
        self.web_app = web_app

        self.web_app.detector = MagicMock()
        self.web_app.detector.detect_faces.return_value = [(10, 10, 40, 40)]
        self.web_app.detector.adjust_detection.side_effect = lambda face, adj: face
        self.web_app.censor = MagicMock()
        self.web_app.censor.draw_detection_boxes.side_effect = lambda img, faces, **kw: img.copy()
        self.web_app.feedback = MagicMock()
        self.web_app.feedback.get_learned_parameters.return_value = {
            'box_scale': 1.0, 'offset_x': 0, 'offset_y': 0,
        }
        self.web_app.temp_storage.clear()

        self.client = self.web_app.app.test_client()

    def test_detect_no_image_returns_400(self):
        resp = self.client.post('/api/detect')
        self.assertEqual(resp.status_code, 400)

    def test_detect_valid_image_returns_faces(self):
        img_bytes = _encode_png_bytes(_make_image())
        # Flask test client requires a file-like object for uploads
        data = {'image': (BytesIO(img_bytes), 'test.png', 'image/png')}
        resp = self.client.post(
            '/api/detect',
            data=data,
            content_type='multipart/form-data'
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertIn('faces', body)
        self.assertIn('session_id', body)
        self.assertGreaterEqual(body['count'], 0)

    def test_detect_invalid_bytes_returns_400(self):
        data = {'image': (BytesIO(b'not image data'), 'bad.png', 'image/png')}
        resp = self.client.post(
            '/api/detect',
            data=data,
            content_type='multipart/form-data'
        )
        self.assertEqual(resp.status_code, 400)


class TestWebAppCensor(unittest.TestCase):
    def setUp(self):
        import web_app
        self.web_app = web_app

        self.web_app.detector = MagicMock()
        self.web_app.feedback = MagicMock()
        self.web_app.feedback.get_learned_parameters.return_value = {
            'box_scale': 1.0, 'offset_x': 0, 'offset_y': 0,
        }
        self.web_app.temp_storage.clear()

        self.client = self.web_app.app.test_client()

    def _seed_session(self, session_id: str):
        image = _make_image()
        self.web_app.temp_storage[session_id] = {
            'original': image,
            'faces': [(10, 10, 40, 40)],
            'filename': 'test.png',
            'created_at': time.time(),
        }

    def test_censor_valid_session(self):
        sid = 'test-session-123'
        self._seed_session(sid)
        payload = {'session_id': sid, 'selected_faces': [0], 'method': 'black'}
        resp = self.client.post('/api/censor', json=payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertIn('result', body)

    def test_censor_expired_session_returns_400(self):
        payload = {'session_id': 'nonexistent', 'selected_faces': [0]}
        resp = self.client.post('/api/censor', json=payload)
        self.assertEqual(resp.status_code, 400)


class TestWebAppSessionCleanup(unittest.TestCase):
    def setUp(self):
        import web_app
        self.web_app = web_app
        self.web_app.temp_storage.clear()

    def test_expired_sessions_are_removed(self):
        # Insert an old session
        self.web_app.temp_storage['old'] = {'created_at': time.time() - 7200}
        self.web_app.temp_storage['fresh'] = {'created_at': time.time()}
        self.web_app._cleanup_expired_sessions()
        self.assertNotIn('old', self.web_app.temp_storage)
        self.assertIn('fresh', self.web_app.temp_storage)

    def test_cleanup_endpoint_removes_session(self):
        import web_app
        web_app.temp_storage['mysession'] = {
            'original': _make_image(),
            'faces': [],
            'filename': 'x.png',
            'created_at': time.time(),
        }
        client = web_app.app.test_client()
        resp = client.post('/api/cleanup', json={'session_id': 'mysession'})
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn('mysession', web_app.temp_storage)


class TestWebAppStats(unittest.TestCase):
    def setUp(self):
        import web_app
        self.web_app = web_app
        self.web_app.feedback = MagicMock()
        self.web_app.feedback.get_statistics.return_value = {
            'total_feedback': 5, 'accuracy': 0.8
        }
        self.web_app.feedback.get_learned_parameters.return_value = {
            'scale_factor': 1.1
        }
        self.client = web_app.app.test_client()

    def test_stats_endpoint_returns_200(self):
        resp = self.client.get('/api/stats')
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertIn('statistics', body)
        self.assertIn('parameters', body)


class TestWebAppRealtime(unittest.TestCase):
    def setUp(self):
        import web_app
        self.web_app = web_app
        self.web_app.realtime_sessions.clear()

        self.web_app.detector = MagicMock()
        self.web_app.detector.confidence_threshold = 0.5
        self.web_app.detector.scale_factor = 1.1
        self.web_app.detector.min_neighbors = 5
        self.web_app.detector.min_size = 30
        self.web_app.detector.adjust_detection.side_effect = lambda face, adj: face

        self.web_app.feedback = MagicMock()
        self.web_app.feedback.get_learned_parameters.return_value = {
            'confidence_threshold': 0.55,
            'scale_factor': 1.12,
            'min_neighbors': 6,
            'min_size': 32,
            'box_scale': 1.0,
            'offset_x': 0,
            'offset_y': 0,
        }

        self.client = self.web_app.app.test_client()

    def test_realtime_start_returns_session(self):
        resp = self.client.post('/api/realtime/start', json={'camera_index': 0})
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body['success'])
        self.assertIn('session_id', body)
        self.assertIn('stream_url', body)

    def test_realtime_feedback_invalid_session_returns_400(self):
        resp = self.client.post('/api/realtime/feedback', json={
            'session_id': 'missing',
            'type': 'missed',
        })
        self.assertEqual(resp.status_code, 400)

    def test_realtime_feedback_updates_learning(self):
        sid = 'rt-session-1'
        self.web_app.realtime_sessions[sid] = {
            'session_id': sid,
            'camera_index': 0,
            'created_at': time.time(),
            'active': True,
            'latest_faces': [(5, 5, 20, 20)],
        }

        resp = self.client.post('/api/realtime/feedback', json={
            'session_id': sid,
            'type': 'detection',
            'is_correct': True,
            'face_id': 0,
        })

        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body['success'])
        self.web_app.feedback.record_feedback.assert_called_once()

    def test_realtime_stop_removes_session(self):
        sid = 'rt-session-stop'
        self.web_app.realtime_sessions[sid] = {
            'session_id': sid,
            'camera_index': 0,
            'created_at': time.time(),
            'active': True,
            'latest_faces': [],
        }

        resp = self.client.post('/api/realtime/stop', json={'session_id': sid})
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn(sid, self.web_app.realtime_sessions)

    def test_realtime_state_returns_latest_faces(self):
        sid = 'rt-session-state'
        self.web_app.realtime_sessions[sid] = {
            'session_id': sid,
            'camera_index': 0,
            'created_at': time.time(),
            'active': True,
            'latest_faces': [(10, 20, 30, 40)],
            'latest_frame_shape': {'width': 640, 'height': 480},
        }

        resp = self.client.get(f'/api/realtime/state/{sid}')
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body['success'])
        self.assertEqual(len(body['faces']), 1)
        self.assertEqual(body['faces'][0]['id'], 0)
        self.assertEqual(body['frame']['width'], 640)

    def test_realtime_state_invalid_session_returns_404(self):
        resp = self.client.get('/api/realtime/state/does-not-exist')
        self.assertEqual(resp.status_code, 404)


class TestEncodeDecodeBase64(unittest.TestCase):
    def setUp(self):
        import web_app
        self.web_app = web_app

    def test_round_trip(self):
        image = _make_image(80, 60)
        encoded = self.web_app.encode_image_base64(image)
        self.assertIsInstance(encoded, str)
        decoded = self.web_app.decode_image_base64(encoded)
        self.assertEqual(decoded.shape, image.shape)


if __name__ == "__main__":
    unittest.main()
