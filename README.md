# ML Face Censor 🎭

A Python-based machine learning tool for automatically detecting and censoring faces in images. Uses OpenCV for face detection with Haar Cascades and optional DNN models, and includes a feedback learning system to improve detection accuracy over time.

## Features

- **🔍 Face Detection**: Uses OpenCV's Haar Cascades (fast) or DNN models (more accurate)
- **⬛ Multiple Censoring Methods**: Black box, blur, or pixelate
- **📁 Batch Processing**: Process entire folders of images at once
- **📊 Feedback Learning**: Improve detection accuracy through positive/negative feedback
- **👁️ Preview Mode**: Review detections before applying censoring
- **🎛️ Interactive Mode**: Provide real-time feedback on detections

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

### Batch Processing

Process all images in a folder:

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

## Command Line Options

| Option | Short | Description |
|--------|-------|-------------|
| `--image` | `-i` | Path to a single image |
| `--folder` | `-f` | Path to a folder of images |
| `--output` | `-o` | Output path |
| `--method` | `-m` | Censoring method: `black`, `blur`, `pixelate` |
| `--dnn` | | Use DNN model for detection |
| `--preview` | `-p` | Show preview before processing |
| `--interactive` | | Enable feedback mode |
| `--stats` | | Show feedback statistics |
| `--reset` | | Reset learned parameters |

## Project Structure

```
ml-face-censor/
├── main.py              # Main entry point and CLI
├── face_detector.py     # Face detection logic
├── censor.py            # Image censoring utilities
├── feedback_system.py   # Feedback collection and learning
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── feedback_data/       # Stored feedback and parameters (auto-created)
    ├── feedback.json
    └── learned_parameters.json
```

## How the Feedback System Works

1. **Detection Recording**: Each detection is logged with its bounding box coordinates
2. **User Feedback**: Users mark detections as correct, incorrect, or false positives
3. **Parameter Adjustment**: The system adjusts detection parameters based on feedback:
   - False positives → Increase confidence threshold
   - Missed detections → Decrease confidence threshold
   - Incorrect boxes → Adjust box scale and offset
4. **Continuous Learning**: Parameters are persisted and applied to future detections

## Dependencies

- **OpenCV** (opencv-python): Image processing and face detection
- **NumPy**: Numerical operations
- **Pillow**: Image file handling

## License

MIT License - Feel free to use and modify for your projects.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.
