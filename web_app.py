"""
Web Interface for ML Face Censor
Flask-based frontend for face detection and censoring
"""

import base64
import io
import logging
import os
import time
import uuid
from threading import Lock
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file, Response
from PIL import Image

from face_detector import FaceDetector
from censor import FaceCensor
from feedback_system import FeedbackSystem

logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Global instances
detector = FaceDetector()
censor = FaceCensor()
feedback = FeedbackSystem()

# Temporary storage for processed images
temp_storage = {}
temp_storage_lock = Lock()
realtime_sessions = {}
realtime_lock = Lock()

# Sessions older than this (seconds) are eligible for cleanup
SESSION_TTL = 3600  # 1 hour
MAX_SESSIONS = 200
REALTIME_SESSION_TTL = 1800  # 30 minutes


def _cleanup_expired_sessions():
    """Remove sessions that have exceeded SESSION_TTL."""
    cutoff = time.time() - SESSION_TTL
    expired = [
        sid for sid, data in temp_storage.items()
        if data.get('created_at', time.time()) < cutoff
    ]
    for sid in expired:
        logger.debug("Cleaning up expired session %s", sid)
        del temp_storage[sid]


def _store_session(session_id: str, data: dict):
    """Store a detection session and trim old data to cap memory usage."""
    with temp_storage_lock:
        _cleanup_expired_sessions()

        if len(temp_storage) >= MAX_SESSIONS:
            oldest = min(
                temp_storage.items(),
                key=lambda item: item[1].get('created_at', time.time())
            )[0]
            del temp_storage[oldest]

        temp_storage[session_id] = data


def _refresh_detector_from_feedback() -> dict:
    """Apply learned parameters immediately so feedback impacts live detection."""
    params = feedback.get_learned_parameters()
    detector.confidence_threshold = float(
        params.get('confidence_threshold', detector.confidence_threshold)
    )
    detector.scale_factor = max(1.01, float(params.get('scale_factor', detector.scale_factor)))
    detector.min_neighbors = max(1, int(round(params.get('min_neighbors', detector.min_neighbors))))
    detector.min_size = max(10, int(params.get('min_size', detector.min_size)))
    return params


def _adjust_faces_with_feedback(face_boxes: list) -> list:
    """Adjust detections using current feedback-learned box parameters."""
    params = feedback.get_learned_parameters()
    adjustment = {
        'scale': params.get('box_scale', 1.0),
        'offset_x': int(params.get('offset_x', 0)),
        'offset_y': int(params.get('offset_y', 0)),
    }
    return [detector.adjust_detection(face, adjustment) for face in face_boxes]


def _cleanup_realtime_sessions():
    """Drop stale realtime sessions to avoid memory growth."""
    cutoff = time.time() - REALTIME_SESSION_TTL
    expired = [
        sid for sid, data in realtime_sessions.items()
        if data.get('created_at', time.time()) < cutoff
    ]
    for sid in expired:
        realtime_sessions.pop(sid, None)


def encode_image_base64(image: np.ndarray) -> str:
    """Convert numpy image to base64 string"""
    _, buffer = cv2.imencode('.png', image)
    return base64.b64encode(buffer).decode('utf-8')


def decode_image_base64(base64_str: str) -> np.ndarray:
    """Convert base64 string to numpy image"""
    img_data = base64.b64decode(base64_str)
    nparr = np.frombuffer(img_data, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid base64 image data")
    return image


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/api/detect', methods=['POST'])
def detect_faces():
    """Detect faces in uploaded image"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    try:
        # Read image
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Invalid image format'}), 400
        
        # Detect faces
        faces = detector.detect_faces(image)
        
        # Apply learned adjustments
        adjusted_faces = _adjust_faces_with_feedback(faces)
        
        # Create preview with detection boxes
        preview = censor.draw_detection_boxes(image, adjusted_faces)
        
        # Generate session ID
        session_id = str(uuid.uuid4())
        
        # Convert faces to native Python types for storage
        faces_native = [(int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in adjusted_faces]
        
        # Store data for later use
        _store_session(session_id, {
            'original': image,
            'faces': faces_native,
            'filename': file.filename,
            'created_at': time.time(),
        })
        
        # Convert faces to list of dicts for JSON (ensure native Python types)
        faces_data = [
            {'id': i, 'x': int(f[0]), 'y': int(f[1]), 'w': int(f[2]), 'h': int(f[3]), 'selected': True}
            for i, f in enumerate(faces_native)
        ]
        
        return jsonify({
            'session_id': session_id,
            'preview': encode_image_base64(preview),
            'original': encode_image_base64(image),
            'faces': faces_data,
            'count': len(faces_data)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/censor', methods=['POST'])
def apply_censor():
    """Apply censoring to selected faces"""
    data = request.json or {}
    
    session_id = data.get('session_id')
    selected_faces = data.get('selected_faces', [])
    method = data.get('method', 'black')

    if not isinstance(selected_faces, list):
        return jsonify({'error': 'selected_faces must be a list'}), 400
    
    with temp_storage_lock:
        if session_id not in temp_storage:
            return jsonify({'error': 'Session expired, please upload again'}), 400
        session = temp_storage[session_id]
    
    try:
        image = session['original'].copy()
        all_faces = session['faces']
        
        # Filter to only selected faces
        valid_indices = []
        for idx in selected_faces:
            if isinstance(idx, int) and 0 <= idx < len(all_faces):
                valid_indices.append(idx)

        faces_to_censor = [all_faces[i] for i in valid_indices]
        
        # Apply censoring with selected method
        censor_obj = FaceCensor(method=method)
        result = censor_obj.censor_faces(image, faces_to_censor)
        
        # Store result
        with temp_storage_lock:
            if session_id in temp_storage:
                temp_storage[session_id]['result'] = result
        
        return jsonify({
            'result': encode_image_base64(result),
            'censored_count': len(faces_to_censor)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/download/<session_id>')
def download_image(session_id):
    """Download the censored image"""
    with temp_storage_lock:
        if session_id not in temp_storage:
            return jsonify({'error': 'Session expired'}), 400
        session = temp_storage[session_id]
    
    if 'result' not in session:
        return jsonify({'error': 'No censored image available'}), 400
    
    # Encode to PNG
    _, buffer = cv2.imencode('.png', session['result'])
    
    # Create filename
    original_name = Path(session['filename']).stem
    output_name = f"{original_name}_censored.png"
    
    return send_file(
        io.BytesIO(buffer),
        mimetype='image/png',
        as_attachment=True,
        download_name=output_name
    )


@app.route('/api/feedback', methods=['POST'])
def record_feedback():
    """Record user feedback on detections"""
    data = request.json or {}
    
    session_id = data.get('session_id')
    face_id = data.get('face_id')
    is_correct = data.get('is_correct', True)
    feedback_type = data.get('type', 'detection')
    
    with temp_storage_lock:
        if session_id not in temp_storage:
            return jsonify({'error': 'Session expired'}), 400
        session = temp_storage[session_id]
    
    try:
        if feedback_type == 'false_positive' and face_id is not None:
            if not isinstance(face_id, int) or not (0 <= face_id < len(session['faces'])):
                return jsonify({'error': 'Invalid face_id'}), 400
            face = session['faces'][face_id]
            feedback.record_false_positive(
                image_path=session['filename'],
                face_index=face_id,
                false_box=face
            )
        elif feedback_type == 'missed':
            feedback.record_missed_face(
                image_path=session['filename'],
                missed_box=(0, 0, 0, 0),
                notes="Reported via web interface"
            )
        elif face_id is not None:
            if not isinstance(face_id, int) or not (0 <= face_id < len(session['faces'])):
                return jsonify({'error': 'Invalid face_id'}), 400
            face = session['faces'][face_id]
            feedback.record_feedback(
                image_path=session['filename'],
                face_index=face_id,
                detected_box=face,
                is_correct=is_correct
            )

        params = _refresh_detector_from_feedback()
        
        return jsonify({
            'success': True,
            'message': 'Feedback recorded',
            'updated_parameters': params,
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/realtime/start', methods=['POST'])
def realtime_start():
    """Create a realtime webcam session for MJPEG streaming."""
    data = request.json or {}
    camera_index = int(data.get('camera_index', 0))
    method = data.get('method', 'black')
    detect_every = max(1, int(data.get('detect_every', 2)))
    resize_width = max(0, int(data.get('resize_width', 640)))

    if method not in {'black', 'blur', 'pixelate'}:
        return jsonify({'error': 'Invalid method'}), 400

    session_id = str(uuid.uuid4())
    with realtime_lock:
        _cleanup_realtime_sessions()
        realtime_sessions[session_id] = {
            'session_id': session_id,
            'camera_index': camera_index,
            'method': method,
            'detect_every': detect_every,
            'resize_width': resize_width,
            'created_at': time.time(),
            'last_seen': time.time(),
            'active': True,
            'latest_faces': [],
            'latest_frame_shape': None,
        }

    return jsonify({
        'success': True,
        'session_id': session_id,
        'stream_url': f'/api/realtime/stream/{session_id}',
    })


@app.route('/api/realtime/stream/<session_id>')
def realtime_stream(session_id):
    """Stream live censored webcam frames as MJPEG."""
    with realtime_lock:
        session = realtime_sessions.get(session_id)

    if not session:
        return jsonify({'error': 'Realtime session not found'}), 404

    def generate_frames():
        cap = cv2.VideoCapture(int(session.get('camera_index', 0)))
        if not cap.isOpened():
            logger.error("Could not open camera %s for realtime stream", session.get('camera_index'))
            return

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frame_idx = 0
        last_faces = []
        censor_obj = FaceCensor(method=session.get('method', 'black'))
        last_tick = cv2.getTickCount()

        try:
            while True:
                with realtime_lock:
                    current = realtime_sessions.get(session_id)
                    if not current or not current.get('active', False):
                        break
                    detect_every = max(1, int(current.get('detect_every', 2)))
                    resize_width = max(0, int(current.get('resize_width', 640)))

                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % detect_every == 0:
                    detection_frame = frame
                    scale = 1.0

                    if resize_width > 0 and frame.shape[1] > resize_width:
                        scale = frame.shape[1] / float(resize_width)
                        resized_h = max(1, int(round(frame.shape[0] / scale)))
                        detection_frame = cv2.resize(frame, (resize_width, resized_h))

                    faces = detector.detect_faces(detection_frame)
                    if scale != 1.0:
                        faces = [
                            (
                                int(round(x * scale)),
                                int(round(y * scale)),
                                int(round(w * scale)),
                                int(round(h * scale)),
                            )
                            for x, y, w, h in faces
                        ]
                    last_faces = _adjust_faces_with_feedback(faces)

                result = censor_obj.censor_faces(frame, last_faces)

                for i, (x, y, w, h) in enumerate(last_faces):
                    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 200, 255), 2)
                    cv2.putText(
                        result,
                        f"ID {i}",
                        (x, max(16, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 200, 255),
                        2,
                    )

                now = cv2.getTickCount()
                elapsed = (now - last_tick) / cv2.getTickFrequency()
                last_tick = now
                fps = 1.0 / elapsed if elapsed > 0 else 0.0

                cv2.putText(
                    result,
                    f"FPS: {fps:5.1f}  Faces: {len(last_faces)}",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )

                ok, buffer = cv2.imencode('.jpg', result, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if not ok:
                    continue

                with realtime_lock:
                    current = realtime_sessions.get(session_id)
                    if current:
                        current['latest_faces'] = [
                            (int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in last_faces
                        ]
                        current['latest_frame_shape'] = {
                            'width': int(result.shape[1]),
                            'height': int(result.shape[0]),
                        }
                        current['last_seen'] = time.time()

                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' +
                    buffer.tobytes() +
                    b'\r\n'
                )
                frame_idx += 1
        finally:
            cap.release()

    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/api/realtime/feedback', methods=['POST'])
def realtime_feedback():
    """Record feedback from the realtime stream and apply learning immediately."""
    data = request.json or {}
    session_id = data.get('session_id')
    face_id = data.get('face_id', 0)
    is_correct = bool(data.get('is_correct', True))
    feedback_type = data.get('type', 'detection')

    with realtime_lock:
        session = realtime_sessions.get(session_id)

    if not session:
        return jsonify({'error': 'Realtime session not found'}), 400

    latest_faces = session.get('latest_faces', [])
    image_label = f"realtime_camera_{session.get('camera_index', 0)}"

    try:
        if feedback_type == 'false_positive':
            if not isinstance(face_id, int) or not (0 <= face_id < len(latest_faces)):
                return jsonify({'error': 'Invalid face_id for realtime session'}), 400
            feedback.record_false_positive(
                image_path=image_label,
                face_index=face_id,
                false_box=latest_faces[face_id],
            )
        elif feedback_type == 'missed':
            feedback.record_missed_face(
                image_path=image_label,
                missed_box=(0, 0, 0, 0),
                notes='Reported in realtime stream',
            )
        else:
            if not isinstance(face_id, int) or not (0 <= face_id < len(latest_faces)):
                return jsonify({'error': 'Invalid face_id for realtime session'}), 400
            feedback.record_feedback(
                image_path=image_label,
                face_index=face_id,
                detected_box=latest_faces[face_id],
                is_correct=is_correct,
            )

        params = _refresh_detector_from_feedback()
        return jsonify({
            'success': True,
            'message': 'Realtime feedback recorded and applied',
            'updated_parameters': params,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/realtime/state/<session_id>')
def realtime_state(session_id):
    """Return latest realtime metadata (faces and frame size)."""
    with realtime_lock:
        session = realtime_sessions.get(session_id)

    if not session:
        return jsonify({'error': 'Realtime session not found'}), 404

    faces_data = [
        {
            'id': i,
            'x': int(f[0]),
            'y': int(f[1]),
            'w': int(f[2]),
            'h': int(f[3]),
        }
        for i, f in enumerate(session.get('latest_faces', []))
    ]

    return jsonify({
        'success': True,
        'session_id': session_id,
        'faces': faces_data,
        'frame': session.get('latest_frame_shape'),
        'active': bool(session.get('active', False)),
    })


@app.route('/api/realtime/stop', methods=['POST'])
def realtime_stop():
    """Stop and remove an active realtime session."""
    data = request.json or {}
    session_id = data.get('session_id')

    with realtime_lock:
        session = realtime_sessions.get(session_id)
        if not session:
            return jsonify({'error': 'Realtime session not found'}), 400
        session['active'] = False
        realtime_sessions.pop(session_id, None)

    return jsonify({'success': True})


@app.route('/api/stats')
def get_stats():
    """Get feedback statistics"""
    stats = feedback.get_statistics()
    params = feedback.get_learned_parameters()
    
    return jsonify({
        'statistics': stats,
        'parameters': params
    })


@app.route('/api/cleanup', methods=['POST'])
def cleanup_session():
    """Clean up session data"""
    data = request.json or {}
    session_id = data.get('session_id')
    
    with temp_storage_lock:
        if session_id in temp_storage:
            del temp_storage[session_id]
    
    return jsonify({'success': True})


if __name__ == '__main__':
    # Create templates and static folders
    Path('templates').mkdir(exist_ok=True)
    Path('static').mkdir(exist_ok=True)
    
    print("\n" + "=" * 50)
    print("🎭 ML Face Censor - Web Interface")
    print("=" * 50)
    print("Open your browser at: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    print("=" * 50 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
