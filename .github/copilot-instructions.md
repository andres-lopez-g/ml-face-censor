# ML Face Censor Project

## Project Overview
This is a Python-based machine learning project for censoring faces in images. It uses OpenCV for face detection and covers detected faces with black rectangles.

## Features
- Face detection using Haar Cascades and optionally deep learning models
- Automatic face censoring with black rectangles
- Positive/negative feedback system for learning
- Batch image processing support
- Command-line interface

## Project Structure
- `main.py` - Main entry point and CLI
- `face_detector.py` - Face detection logic
- `feedback_system.py` - Feedback collection and learning
- `censor.py` - Image censoring utilities
- `requirements.txt` - Python dependencies

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the program: `python main.py --image path/to/image.jpg`
3. For batch processing: `python main.py --folder path/to/images/`

## Feedback System
The feedback system allows users to mark detections as correct or incorrect, which is saved to improve future detections.
