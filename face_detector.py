"""
Face Detection Module
Uses OpenCV Haar Cascades and DNN models for face detection
"""

import logging
import cv2
import numpy as np
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class FaceDetector:
    """Face detector using OpenCV Haar Cascades and optional DNN"""
    
    def __init__(self, use_dnn: bool = False, confidence_threshold: float = 0.5,
                 scale_factor: float = 1.1, min_neighbors: int = 5,
                 min_size: int = 30):
        """
        Initialize the face detector

        Args:
            use_dnn: Use deep learning model instead of Haar Cascades
            confidence_threshold: Minimum confidence for DNN detections
            scale_factor: Image scale factor for Haar Cascade detection
            min_neighbors: Minimum neighbour count for Haar Cascade detection
            min_size: Minimum face size in pixels for Haar Cascade detection
        """
        self.use_dnn = use_dnn
        self.confidence_threshold = confidence_threshold
        self.scale_factor = max(1.01, float(scale_factor))
        self.min_neighbors = max(1, int(round(min_neighbors)))
        self.min_size = max(10, int(min_size))
        
        if self.scale_factor != float(scale_factor):
            logger.warning(
                "scale_factor %.3f is below minimum (1.01); clamped to %.3f",
                float(scale_factor), self.scale_factor,
            )
        if self.min_neighbors != int(round(min_neighbors)):
            logger.warning(
                "min_neighbors %d is below minimum (1); clamped to %d",
                int(round(min_neighbors)), self.min_neighbors,
            )
        if self.min_size != int(min_size):
            logger.warning(
                "min_size %d is below minimum (10); clamped to %d",
                int(min_size), self.min_size,
            )
        
        # Load Haar Cascade classifier
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'  # type: ignore[attr-defined]
        self.cascade = cv2.CascadeClassifier(cascade_path)
        
        # Load DNN model if requested
        self.net: Any = None
        if use_dnn:
            self._load_dnn_model()
    
    def _load_dnn_model(self):
        """Load the DNN face detection model"""
        # Using OpenCV's built-in DNN face detector
        model_path = Path(__file__).parent / "models"
        prototxt = model_path / "deploy.prototxt"
        caffemodel = model_path / "res10_300x300_ssd_iter_140000.caffemodel"
        
        if prototxt.exists() and caffemodel.exists():
            self.net = cv2.dnn.readNetFromCaffe(str(prototxt), str(caffemodel))
        else:
            logger.warning("DNN model files not found. Using Haar Cascades instead.")
            self.use_dnn = False
    
    def detect_faces(self, image: np.ndarray) -> list:
        """
        Detect faces in an image
        
        Args:
            image: BGR image as numpy array
            
        Returns:
            List of face bounding boxes as (x, y, width, height)
        """
        if image is None or image.size == 0:
            logger.warning("detect_faces received an empty image")
            return []

        if self.use_dnn and self.net is not None:
            return self._detect_dnn(image)
        else:
            return self._detect_haar(image)
    
    def _detect_haar(self, image: np.ndarray) -> list:
        """
        Detect faces using Haar Cascades

        Args:
            image: BGR image as numpy array

        Returns:
            List of face bounding boxes
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_size, self.min_size),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Convert to list of tuples
        return [tuple(face) for face in faces]
    
    def _detect_dnn(self, image: np.ndarray) -> list:
        """
        Detect faces using DNN model
        
        Args:
            image: BGR image as numpy array
            
        Returns:
            List of face bounding boxes
        """
        if self.net is None:
            return []

        h, w = image.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )
        
        self.net.setInput(blob)
        detections = self.net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype("int")

                x1 = max(0, min(w - 1, x1))
                y1 = max(0, min(h - 1, y1))
                x2 = max(0, min(w, x2))
                y2 = max(0, min(h, y2))

                if x2 <= x1 or y2 <= y1:
                    continue
                
                # Convert to (x, y, width, height) format
                faces.append((x1, y1, x2 - x1, y2 - y1))
        
        return faces
    
    def adjust_detection(self, face: tuple, adjustment: dict) -> tuple:
        """
        Adjust a face detection based on feedback
        
        Args:
            face: Original face bounding box (x, y, w, h)
            adjustment: Dictionary with adjustment parameters
            
        Returns:
            Adjusted face bounding box
        """
        x, y, w, h = face
        
        # Apply adjustments
        scale = adjustment.get('scale', 1.0)
        offset_x = adjustment.get('offset_x', 0)
        offset_y = adjustment.get('offset_y', 0)
        
        # Calculate new dimensions
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Center the scaled box
        new_x = x - (new_w - w) // 2 + offset_x
        new_y = y - (new_h - h) // 2 + offset_y
        
        return (new_x, new_y, new_w, new_h)


def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from file

    Args:
        image_path: Path to the image file

    Returns:
        BGR image as numpy array

    Raises:
        FileNotFoundError: If the image file does not exist
        ValueError: If the image cannot be decoded
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not decode image: {image_path}")
    return image


def save_image(image: np.ndarray, output_path: str) -> None:
    """
    Save an image to file

    Args:
        image: BGR image as numpy array
        output_path: Path to save the image

    Raises:
        OSError: If the image cannot be written
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(output_path, image)
    if not success:
        raise OSError(f"Failed to write image to: {output_path}")
