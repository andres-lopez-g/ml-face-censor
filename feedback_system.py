"""
Feedback Learning System
Collects user feedback on face detections to improve future results
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class FeedbackSystem:
    """System for collecting and learning from user feedback"""
    
    def __init__(self, data_dir: str = "feedback_data"):
        """
        Initialize the feedback system
        
        Args:
            data_dir: Directory to store feedback data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        self.feedback_file = self.data_dir / "feedback.json"
        self.parameters_file = self.data_dir / "learned_parameters.json"
        
        self.feedback_history: List[Dict] = []
        self.learned_parameters: Dict = self._get_default_parameters()
        
        self._load_data()
    
    def _get_default_parameters(self) -> Dict:
        """Get default detection parameters"""
        return {
            "scale_factor": 1.1,
            "min_neighbors": 5,
            "min_size": 30,
            "box_scale": 1.0,
            "offset_x": 0,
            "offset_y": 0,
            "confidence_threshold": 0.5
        }
    
    def _load_data(self):
        """Load existing feedback data"""
        if self.feedback_file.exists():
            try:
                with open(self.feedback_file, 'r') as f:
                    self.feedback_history = json.load(f)
            except json.JSONDecodeError:
                self.feedback_history = []
        
        if self.parameters_file.exists():
            try:
                with open(self.parameters_file, 'r') as f:
                    loaded_params = json.load(f)
                    self.learned_parameters.update(loaded_params)
            except json.JSONDecodeError:
                pass
    
    def _save_data(self):
        """Save feedback data to disk"""
        with open(self.feedback_file, 'w') as f:
            json.dump(self.feedback_history, f, indent=2)
        
        with open(self.parameters_file, 'w') as f:
            json.dump(self.learned_parameters, f, indent=2)
    
    def record_feedback(self, image_path: str, face_index: int,
                       detected_box: Tuple[int, int, int, int],
                       is_correct: bool,
                       corrected_box: Optional[Tuple[int, int, int, int]] = None,
                       notes: str = ""):
        """
        Record user feedback for a detection
        
        Args:
            image_path: Path to the processed image
            face_index: Index of the face in the detection list
            detected_box: Original detected bounding box (x, y, w, h)
            is_correct: Whether the detection was correct
            corrected_box: User-corrected bounding box if incorrect
            notes: Additional notes from the user
        """
        feedback_entry = {
            "timestamp": datetime.now().isoformat(),
            "image_path": str(image_path),
            "face_index": face_index,
            "detected_box": detected_box,
            "is_correct": is_correct,
            "corrected_box": corrected_box,
            "notes": notes
        }
        
        self.feedback_history.append(feedback_entry)
        self._save_data()
        
        # Update learned parameters based on feedback
        self._update_parameters(feedback_entry)
    
    def record_missed_face(self, image_path: str,
                          missed_box: Tuple[int, int, int, int],
                          notes: str = ""):
        """
        Record a face that was missed by the detector
        
        Args:
            image_path: Path to the image
            missed_box: Bounding box of the missed face
            notes: Additional notes
        """
        feedback_entry = {
            "timestamp": datetime.now().isoformat(),
            "image_path": str(image_path),
            "type": "missed_detection",
            "missed_box": missed_box,
            "notes": notes
        }
        
        self.feedback_history.append(feedback_entry)
        self._save_data()
        
        # Adjust sensitivity for missed detections
        self._adjust_for_missed_detection()
    
    def record_false_positive(self, image_path: str, face_index: int,
                             false_box: Tuple[int, int, int, int],
                             notes: str = ""):
        """
        Record a false positive detection
        
        Args:
            image_path: Path to the image
            face_index: Index of the false detection
            false_box: Bounding box of the false detection
            notes: Additional notes
        """
        feedback_entry = {
            "timestamp": datetime.now().isoformat(),
            "image_path": str(image_path),
            "type": "false_positive",
            "face_index": face_index,
            "false_box": false_box,
            "notes": notes
        }
        
        self.feedback_history.append(feedback_entry)
        self._save_data()
        
        # Adjust sensitivity for false positives
        self._adjust_for_false_positive()
    
    def _update_parameters(self, feedback: Dict):
        """
        Update learned parameters based on feedback
        
        Args:
            feedback: Feedback entry dictionary
        """
        if not feedback.get("is_correct") and feedback.get("corrected_box"):
            # Calculate adjustment from the correction
            detected = feedback["detected_box"]
            corrected = feedback["corrected_box"]
            
            # Calculate scale difference
            detected_area = detected[2] * detected[3]
            corrected_area = corrected[2] * corrected[3]
            
            if detected_area > 0:
                scale_adjustment = (corrected_area / detected_area) ** 0.5
                
                # Apply gradual learning (learning rate = 0.1)
                current_scale = self.learned_parameters["box_scale"]
                new_scale = current_scale + 0.1 * (scale_adjustment - current_scale)
                self.learned_parameters["box_scale"] = new_scale
            
            # Calculate offset differences
            offset_x = corrected[0] - detected[0]
            offset_y = corrected[1] - detected[1]
            
            # Update offsets with learning rate
            self.learned_parameters["offset_x"] += 0.1 * offset_x
            self.learned_parameters["offset_y"] += 0.1 * offset_y
            
            self._save_data()
    
    def _adjust_for_missed_detection(self):
        """Adjust parameters to be more sensitive (fewer missed detections)"""
        # Lower min_neighbors to be more sensitive
        current = self.learned_parameters["min_neighbors"]
        self.learned_parameters["min_neighbors"] = max(3, current - 0.5)
        
        # Lower scale factor for finer detection
        current_scale = self.learned_parameters["scale_factor"]
        self.learned_parameters["scale_factor"] = max(1.05, current_scale - 0.02)
        
        # Lower confidence threshold for DNN
        current_conf = self.learned_parameters["confidence_threshold"]
        self.learned_parameters["confidence_threshold"] = max(0.3, current_conf - 0.05)
        
        self._save_data()
    
    def _adjust_for_false_positive(self):
        """Adjust parameters to be less sensitive (fewer false positives)"""
        # Increase min_neighbors to be less sensitive
        current = self.learned_parameters["min_neighbors"]
        self.learned_parameters["min_neighbors"] = min(10, current + 0.5)
        
        # Increase confidence threshold for DNN
        current_conf = self.learned_parameters["confidence_threshold"]
        self.learned_parameters["confidence_threshold"] = min(0.8, current_conf + 0.05)
        
        self._save_data()
    
    def get_learned_parameters(self) -> Dict:
        """Get the current learned parameters"""
        return self.learned_parameters.copy()
    
    def get_statistics(self) -> Dict:
        """Get feedback statistics"""
        total = len(self.feedback_history)
        correct = sum(1 for f in self.feedback_history 
                     if f.get("is_correct", False))
        false_positives = sum(1 for f in self.feedback_history 
                             if f.get("type") == "false_positive")
        missed = sum(1 for f in self.feedback_history 
                    if f.get("type") == "missed_detection")
        
        return {
            "total_feedback": total,
            "correct_detections": correct,
            "incorrect_detections": total - correct - false_positives - missed,
            "false_positives": false_positives,
            "missed_detections": missed,
            "accuracy": correct / total if total > 0 else 0.0
        }
    
    def reset_parameters(self):
        """Reset learned parameters to defaults"""
        self.learned_parameters = self._get_default_parameters()
        self._save_data()
    
    def export_feedback(self, output_path: str):
        """Export feedback data to a file"""
        with open(output_path, 'w') as f:
            json.dump({
                "feedback_history": self.feedback_history,
                "learned_parameters": self.learned_parameters,
                "statistics": self.get_statistics()
            }, f, indent=2)
