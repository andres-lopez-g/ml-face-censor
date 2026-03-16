# ML Face Censor 🎭

A Python-based machine learning tool for automatically detecting and censoring faces in images and videos. Uses OpenCV for face detection with Haar Cascades and optional DNN models, and includes a feedback learning system to improve detection accuracy over time.

## Features

- **🔍 Face Detection**: Uses OpenCV's Haar Cascades (fast) or DNN models (more accurate)
- **⬛ Multiple Censoring Methods**: Black box, blur, or pixelate
- **📁 Batch Processing**: Process entire folders of images at once — supports JPG, PNG, BMP, WebP, TIFF, GIF
- **🎬 Video Processing**: Censor faces in MP4, AVI, MOV, MKV, WebM, and FLV video files
- **📊 Feedback Learning**: Improve detection accuracy through positive/negative feedback; learned parameters (`scale_factor`, `min_neighbors`) are automatically applied to future detections
- **👁️ Preview Mode**: Review detections before applying censoring
- **🎛️ Interactive Mode**: Provide real-time feedback on detections
- **🌐 Web Interface**: Browser-based UI via a built-in Flask server

## Installation

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Censor faces in a single image:

```bash
python main.py --image photo.jpg
```

### Censoring Methods

Choose between different censoring styles:

```bash
# Black box (default)
python main.py --image photo.jpg --method black

# Gaussian blur
python main.py --image photo.jpg --method blur

# Pixelation
python main.py --image photo.jpg --method pixelate
```

### Video Processing

Censor faces in every frame of a video:

```bash
python main.py --video clip.mp4
python main.py --video clip.mp4 --method blur --output clip_censored.mp4
```

Supported video formats: `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.flv`

### Batch Processing

Process all images in a folder (supports JPG, PNG, BMP, WebP, TIFF, GIF):

```bash
python main.py --folder ./photos --output ./censored_photos
```

### Preview Mode

Preview detected faces before censoring:

```bash
python main.py --image photo.jpg --preview
```

### Interactive Feedback Mode

Provide feedback to improve future detections:

```bash
python main.py --image photo.jpg --interactive
```

In interactive mode, you can:
- Mark detections as correct ✓
- Report false positives (detected something that isn't a face)
- Report missed faces

### Using DNN Model

For more accurate detection (requires model files):

```bash
python main.py --image photo.jpg --dnn
```

### View Statistics

See feedback statistics and learned parameters:

```bash
python main.py --stats
```

### Reset Learning

Reset learned parameters to defaults:

```bash
python main.py --reset
```

### Verbose Logging

Enable detailed debug output:

```bash
python main.py --image photo.jpg --verbose
```

### Web Interface

Start the browser-based UI:

```bash
python web_app.py
# Then open http://localhost:5000
```

## Command Line Options

| Option | Short | Description |
|--------|-------|-------------|
| `--image` | `-i` | Path to a single image |
| `--folder` | `-f` | Path to a folder of images |
| `--video` | `-v` | Path to a video file |
| `--output` | `-o` | Output path |
| `--method` | `-m` | Censoring method: `black`, `blur`, `pixelate` |
| `--dnn` | | Use DNN model for detection |
| `--preview` | `-p` | Show preview before processing |
| `--interactive` | | Enable feedback mode |
| `--stats` | | Show feedback statistics |
| `--reset` | | Reset learned parameters |
| `--verbose` | | Enable debug logging |

## Project Structure

```
ml-face-censor/
├── main.py              # Main entry point and CLI
├── face_detector.py     # Face detection logic
├── censor.py            # Image censoring utilities
├── feedback_system.py   # Feedback collection and learning
├── web_app.py           # Flask web interface
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── tests/               # Unit tests
│   ├── test_face_detector.py
│   ├── test_censor.py
│   ├── test_feedback_system.py
│   ├── test_main.py
│   └── test_web_app.py
└── feedback_data/       # Stored feedback and parameters (auto-created)
    ├── feedback.json
    └── learned_parameters.json
```

## Running Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

## How the Feedback System Works

1. **Detection Recording**: Each detection is logged with its bounding box coordinates
2. **User Feedback**: Users mark detections as correct, incorrect, or false positives
3. **Parameter Adjustment**: The system adjusts detection parameters based on feedback:
   - False positives → Increase `min_neighbors` and confidence threshold (stricter)
   - Missed detections → Decrease `min_neighbors` and `scale_factor` (more sensitive)
   - Incorrect boxes → Adjust box scale and offset
4. **Continuous Learning**: Learned parameters (`scale_factor`, `min_neighbors`, `confidence_threshold`, etc.) are persisted to disk and automatically applied when the application starts

## Dependencies

- **OpenCV** (opencv-python): Image processing and face detection
- **NumPy**: Numerical operations
- **Pillow**: Image file handling
- **Flask**: Web interface server

## License

MIT License - Feel free to use and modify for your projects.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.
