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
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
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

# Sessions older than this (seconds) are eligible for cleanup
SESSION_TTL = 3600  # 1 hour


def _cleanup_expired_sessions():
    """Remove sessions that have exceeded SESSION_TTL."""
    cutoff = time.time() - SESSION_TTL
    expired = [sid for sid, data in temp_storage.items()
               if data.get('created_at', time.time()) < cutoff]
    for sid in expired:
        logger.debug("Cleaning up expired session %s", sid)
        del temp_storage[sid]


def encode_image_base64(image: np.ndarray) -> str:
    """Convert numpy image to base64 string"""
    _, buffer = cv2.imencode('.png', image)
    return base64.b64encode(buffer).decode('utf-8')


def decode_image_base64(base64_str: str) -> np.ndarray:
    """Convert base64 string to numpy image"""
    img_data = base64.b64decode(base64_str)
    nparr = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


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
        params = feedback.get_learned_parameters()
        adjusted_faces = []
        for face in faces:
            adjusted = detector.adjust_detection(face, {
                'scale': params.get('box_scale', 1.0),
                'offset_x': int(params.get('offset_x', 0)),
                'offset_y': int(params.get('offset_y', 0))
            })
            adjusted_faces.append(adjusted)
        
        # Create preview with detection boxes
        preview = censor.draw_detection_boxes(image, adjusted_faces)
        
        # Generate session ID
        session_id = str(uuid.uuid4())
        
        # Convert faces to native Python types for storage
        faces_native = [(int(f[0]), int(f[1]), int(f[2]), int(f[3])) for f in adjusted_faces]
        
        # Store data for later use
        temp_storage[session_id] = {
            'original': image,
            'faces': faces_native,
            'filename': file.filename,
            'created_at': time.time(),
        }

        # Clean up stale sessions opportunistically
        _cleanup_expired_sessions()
        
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
    data = request.json
    
    session_id = data.get('session_id')
    selected_faces = data.get('selected_faces', [])
    method = data.get('method', 'black')
    
    if session_id not in temp_storage:
        return jsonify({'error': 'Session expired, please upload again'}), 400
    
    try:
        session = temp_storage[session_id]
        image = session['original'].copy()
        all_faces = session['faces']
        
        # Filter to only selected faces
        faces_to_censor = [all_faces[i] for i in selected_faces if i < len(all_faces)]
        
        # Apply censoring with selected method
        censor_obj = FaceCensor(method=method)
        result = censor_obj.censor_faces(image, faces_to_censor)
        
        # Store result
        session['result'] = result
        
        return jsonify({
            'result': encode_image_base64(result),
            'censored_count': len(faces_to_censor)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/download/<session_id>')
def download_image(session_id):
    """Download the censored image"""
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
    data = request.json
    
    session_id = data.get('session_id')
    face_id = data.get('face_id')
    is_correct = data.get('is_correct', True)
    feedback_type = data.get('type', 'detection')
    
    if session_id not in temp_storage:
        return jsonify({'error': 'Session expired'}), 400
    
    try:
        session = temp_storage[session_id]
        
        if feedback_type == 'false_positive' and face_id is not None:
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
            face = session['faces'][face_id]
            feedback.record_feedback(
                image_path=session['filename'],
                face_index=face_id,
                detected_box=face,
                is_correct=is_correct
            )
        
        return jsonify({'success': True, 'message': 'Feedback recorded'})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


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
    data = request.json
    session_id = data.get('session_id')
    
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
