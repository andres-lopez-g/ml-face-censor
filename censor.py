"""
Image Censoring Module
Applies censoring effects to detected faces
"""

import cv2
import numpy as np


class FaceCensor:
    """Apply censoring effects to faces in images"""
    
    def __init__(self, method: str = "black"):
        """
        Initialize the face censor
        
        Args:
            method: Censoring method ('black', 'blur', 'pixelate')
        """
        self.method = method
    
    def censor_face(self, image: np.ndarray, face: tuple) -> np.ndarray:
        """
        Apply censoring to a single face region
        
        Args:
            image: BGR image as numpy array
            face: Face bounding box as (x, y, width, height)
            
        Returns:
            Image with censored face
        """
        x, y, w, h = face
        
        # Ensure coordinates are within image bounds
        x = max(0, x)
        y = max(0, y)
        x2 = min(image.shape[1], x + w)
        y2 = min(image.shape[0], y + h)
        
        if self.method == "black":
            image = self._apply_black_box(image, x, y, x2, y2)
        elif self.method == "blur":
            image = self._apply_blur(image, x, y, x2, y2)
        elif self.method == "pixelate":
            image = self._apply_pixelate(image, x, y, x2, y2)
        
        return image
    
    def censor_faces(self, image: np.ndarray, faces: list) -> np.ndarray:
        """
        Apply censoring to multiple faces
        
        Args:
            image: BGR image as numpy array
            faces: List of face bounding boxes
            
        Returns:
            Image with all faces censored
        """
        result = image.copy()
        for face in faces:
            result = self.censor_face(result, face)
        return result
    
    def _apply_black_box(self, image: np.ndarray, x1: int, y1: int, 
                         x2: int, y2: int) -> np.ndarray:
        """Apply a black rectangle over the face region"""
        result = image.copy()
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 0, 0), -1)
        return result
    
    def _apply_blur(self, image: np.ndarray, x1: int, y1: int,
                    x2: int, y2: int) -> np.ndarray:
        """Apply Gaussian blur to the face region"""
        result = image.copy()
        roi = result[y1:y2, x1:x2]
        
        if roi.size > 0:
            # Apply strong Gaussian blur
            blurred = cv2.GaussianBlur(roi, (99, 99), 30)
            result[y1:y2, x1:x2] = blurred
        
        return result
    
    def _apply_pixelate(self, image: np.ndarray, x1: int, y1: int,
                        x2: int, y2: int, pixel_size: int = 10) -> np.ndarray:
        """Apply pixelation effect to the face region"""
        result = image.copy()
        roi = result[y1:y2, x1:x2]
        
        if roi.size > 0:
            h, w = roi.shape[:2]
            
            # Shrink and then expand to create pixelation effect
            small = cv2.resize(roi, (max(1, w // pixel_size), 
                                     max(1, h // pixel_size)),
                              interpolation=cv2.INTER_LINEAR)
            pixelated = cv2.resize(small, (w, h), 
                                   interpolation=cv2.INTER_NEAREST)
            result[y1:y2, x1:x2] = pixelated
        
        return result
    
    def draw_detection_boxes(self, image: np.ndarray, faces: list,
                            color: tuple = (0, 255, 0), 
                            thickness: int = 2) -> np.ndarray:
        """
        Draw bounding boxes around detected faces (for preview)
        
        Args:
            image: BGR image as numpy array
            faces: List of face bounding boxes
            color: Box color in BGR format
            thickness: Line thickness
            
        Returns:
            Image with detection boxes drawn
        """
        result = image.copy()
        for i, (x, y, w, h) in enumerate(faces):
            cv2.rectangle(result, (x, y), (x + w, y + h), color, thickness)
            # Add label with face number
            label = f"Face {i + 1}"
            cv2.putText(result, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return result
