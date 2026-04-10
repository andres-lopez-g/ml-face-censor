"""
ML Face Censor - Main Entry Point
Detects and censors faces in images with feedback learning
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import cv2

from face_detector import FaceDetector, load_image, save_image
from censor import FaceCensor
from feedback_system import FeedbackSystem

# Configure module-level logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Image extensions supported during batch processing
SUPPORTED_IMAGE_EXTENSIONS = (
    '.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif', '.gif'
)

# Video extensions supported during batch processing
SUPPORTED_VIDEO_EXTENSIONS = (
    '.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'
)


class FaceCensorApp:
    """Main application for face detection and censoring"""
    
    def __init__(self, use_dnn: bool = False, censor_method: str = "black"):
        """
        Initialize the application

        Args:
            use_dnn: Use DNN model for face detection
            censor_method: Method for censoring ('black', 'blur', 'pixelate')
        """
        self.feedback = FeedbackSystem()
        
        # Get learned parameters and pass them to the detector so that the
        # feedback-learning loop actually influences future detections.
        params = self.feedback.get_learned_parameters()
        
        self.detector = FaceDetector(
            use_dnn=use_dnn,
            confidence_threshold=params.get("confidence_threshold", 0.5),
            scale_factor=params.get("scale_factor", 1.1),
            min_neighbors=params.get("min_neighbors", 5),
            min_size=params.get("min_size", 30),
        )
        self.censor = FaceCensor(method=censor_method)
        self.learned_params = params

    def _adjust_faces(self, faces: list) -> list:
        """Apply learned feedback adjustments to detected face boxes."""
        adjusted_faces = []
        adjustment = {
            'scale': self.learned_params.get('box_scale', 1.0),
            'offset_x': int(self.learned_params.get('offset_x', 0)),
            'offset_y': int(self.learned_params.get('offset_y', 0)),
        }
        for face in faces:
            adjusted_faces.append(self.detector.adjust_detection(face, adjustment))
        return adjusted_faces
    
    def process_image(self, image_path: str, output_path: Optional[str] = None,
                     preview: bool = False, interactive: bool = False) -> str:
        """
        Process a single image

        Args:
            image_path: Path to input image
            output_path: Path for output image (auto-generated if None)
            preview: Show preview before saving
            interactive: Enable interactive feedback mode

        Returns:
            Path to the saved output image
        """
        # Load image
        image = load_image(image_path)
        
        # Detect faces
        faces = self.detector.detect_faces(image)
        logger.info("Detected %d face(s) in %s", len(faces), image_path)
        print(f"Detected {len(faces)} face(s) in {image_path}")
        
        # Apply learned adjustments to faces
        adjusted_faces = self._adjust_faces(faces)
        
        if preview or interactive:
            self._show_preview(image, adjusted_faces, image_path, interactive)
        
        # Apply censoring
        censored = self.censor.censor_faces(image, adjusted_faces)
        
        # Generate output path if not provided
        if output_path is None:
            path = Path(image_path)
            output_path = str(path.parent / f"{path.stem}_censored{path.suffix}")
        
        # Save result
        save_image(censored, output_path)
        logger.info("Saved censored image to %s", output_path)
        print(f"Saved censored image to {output_path}")
        
        return output_path
    
    def _show_preview(self, image, faces: list, image_path: str, 
                     interactive: bool = False):
        """
        Show a preview of detected faces
        
        Args:
            image: Original image
            faces: List of face bounding boxes
            image_path: Path to the image
            interactive: Enable interactive feedback
        """
        # Draw detection boxes
        preview = self.censor.draw_detection_boxes(image, faces)
        
        # Resize for display if too large
        max_dim = 800
        h, w = preview.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            preview = cv2.resize(preview, (int(w * scale), int(h * scale)))
        
        window_name = "Face Detection Preview - Press any key to continue"
        cv2.imshow(window_name, preview)
        
        if interactive:
            print("\n--- Interactive Feedback Mode ---")
            print("Review the detected faces in the preview window.")
            print("Press any key to close the preview and provide feedback.\n")
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        if interactive:
            self._collect_feedback(image_path, faces)
    
    def _collect_feedback(self, image_path: str, faces: list):
        """
        Collect user feedback on detections
        
        Args:
            image_path: Path to the image
            faces: List of detected faces
        """
        print(f"\nFeedback for {len(faces)} detected face(s):")
        print("-" * 40)
        
        for i, face in enumerate(faces):
            print(f"\nFace {i + 1}: {face}")
            response = input("Was this detection correct? (y/n/skip): ").lower().strip()
            
            if response == 'y':
                self.feedback.record_feedback(
                    image_path=image_path,
                    face_index=i,
                    detected_box=face,
                    is_correct=True
                )
                print("✓ Recorded as correct")
                
            elif response == 'n':
                # Ask for more details
                fp = input("Is this a false positive (not a face)? (y/n): ").lower().strip()
                
                if fp == 'y':
                    self.feedback.record_false_positive(
                        image_path=image_path,
                        face_index=i,
                        false_box=face
                    )
                    print("✓ Recorded as false positive")
                else:
                    self.feedback.record_feedback(
                        image_path=image_path,
                        face_index=i,
                        detected_box=face,
                        is_correct=False
                    )
                    print("✓ Recorded as incorrect detection")
        
        # Ask about missed faces
        missed = input("\nWere there any faces that were not detected? (y/n): ").lower().strip()
        if missed == 'y':
            self.feedback.record_missed_face(
                image_path=image_path,
                missed_box=(0, 0, 0, 0),  # Placeholder
                notes="User reported missed detection"
            )
            print("✓ Recorded missed detection")
        
        # Show statistics
        stats = self.feedback.get_statistics()
        print(f"\n--- Feedback Statistics ---")
        print(f"Total feedback entries: {stats['total_feedback']}")
        print(f"Accuracy: {stats['accuracy']:.1%}")
    
    def process_folder(self, folder_path: str, output_folder: Optional[str] = None,
                       extensions: tuple = SUPPORTED_IMAGE_EXTENSIONS):
        """
        Process all images in a folder

        Args:
            folder_path: Path to folder containing images
            output_folder: Path for output images
            extensions: Valid image file extensions
        """
        folder = Path(folder_path)
        
        if output_folder:
            out_folder = Path(output_folder)
            out_folder.mkdir(exist_ok=True)
        else:
            out_folder = folder / "censored"
            out_folder.mkdir(exist_ok=True)
        
        # Find all images (case-insensitive extension matching)
        images = []
        for ext in extensions:
            images.extend(folder.glob(f"*{ext}"))
            images.extend(folder.glob(f"*{ext.upper()}"))
        # Deduplicate while preserving order (glob may match some twice on
        # case-insensitive file-systems)
        seen = set()
        unique_images = []
        for p in images:
            if p not in seen:
                seen.add(p)
                unique_images.append(p)
        images = sorted(unique_images)
        
        logger.info("Found %d images in %s", len(images), folder_path)
        print(f"Found {len(images)} images in {folder_path}")
        
        success_count = 0
        error_count = 0
        for i, image_path in enumerate(images, 1):
            print(f"\n[{i}/{len(images)}] Processing {image_path.name}")
            
            output_path = out_folder / f"{image_path.stem}_censored{image_path.suffix}"
            
            try:
                self.process_image(str(image_path), str(output_path))
                success_count += 1
            except Exception as e:
                logger.error("Error processing %s: %s", image_path.name, e)
                print(f"Error processing {image_path.name}: {e}")
                error_count += 1
        
        print(f"\n✓ Batch processing complete. "
              f"{success_count} succeeded, {error_count} failed. "
              f"Output saved to {out_folder}")

    def process_video(self, video_path: str, output_path: Optional[str] = None,
                      detect_every_n_frames: int = 2,
                      resize_width: int = 640) -> str:
        """
        Process a video file, censoring faces in every frame.

        Args:
            video_path: Path to the input video file
            output_path: Path for the output video (auto-generated if None)

        Returns:
            Path to the saved output video

        Raises:
            FileNotFoundError: If the video file does not exist
            OSError: If the video cannot be read or written
        """
        detect_every_n_frames = max(1, int(detect_every_n_frames))
        resize_width = max(0, int(resize_width))

        video_file = Path(video_path)
        if not video_file.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(str(video_file))
        if not cap.isOpened():
            raise OSError(f"Could not open video: {video_path}")

        # Gather video properties
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Build output path
        if output_path is None:
            output_path = str(
                video_file.parent / f"{video_file.stem}_censored{video_file.suffix}"
            )

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # type: ignore[attr-defined]
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        if not out.isOpened():
            cap.release()
            raise OSError(f"Could not create output video: {output_path}")

        logger.info("Processing video %s (%d frames)", video_path, total_frames)
        print(f"Processing video: {video_path}")
        if total_frames > 0:
            print(f"  {total_frames} frames at {fps:.1f} fps")
        print(
            f"  Detection every {detect_every_n_frames} frame(s), "
            f"resize width: {resize_width if resize_width > 0 else 'original'}"
        )

        frame_idx = 0
        last_faces = []
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % detect_every_n_frames == 0:
                    detection_frame = frame
                    scale = 1.0

                    if resize_width > 0 and frame.shape[1] > resize_width:
                        scale = frame.shape[1] / float(resize_width)
                        resized_h = max(1, int(round(frame.shape[0] / scale)))
                        detection_frame = cv2.resize(frame, (resize_width, resized_h))

                    faces = self.detector.detect_faces(detection_frame)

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

                    last_faces = self._adjust_faces(faces)

                adjusted_faces = last_faces

                censored_frame = self.censor.censor_faces(frame, adjusted_faces)
                out.write(censored_frame)
                frame_idx += 1

                if frame_idx % 100 == 0:
                    logger.debug("Processed %d/%d frames", frame_idx,
                                 total_frames if total_frames > 0 else 0)
        finally:
            cap.release()
            out.release()

        logger.info("Saved censored video to %s", output_path)
        print(f"✓ Saved censored video to {output_path} ({frame_idx} frames processed)")
        return output_path

    def process_realtime(self, camera_index: int = 0,
                         detect_every_n_frames: int = 2,
                         resize_width: int = 640) -> None:
        """Run real-time face censoring from a webcam stream."""
        detect_every_n_frames = max(1, int(detect_every_n_frames))
        resize_width = max(0, int(resize_width))

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise OSError(f"Could not open camera index {camera_index}")

        # Reduce queueing latency when backend supports it.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        print("\nReal-time censor mode")
        print("Press 'q' to quit")

        frame_idx = 0
        last_faces = []
        last_tick = cv2.getTickCount()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Camera frame read failed; stopping realtime mode")
                    break

                if frame_idx % detect_every_n_frames == 0:
                    detection_frame = frame
                    scale = 1.0

                    if resize_width > 0 and frame.shape[1] > resize_width:
                        scale = frame.shape[1] / float(resize_width)
                        resized_h = max(1, int(round(frame.shape[0] / scale)))
                        detection_frame = cv2.resize(frame, (resize_width, resized_h))

                    faces = self.detector.detect_faces(detection_frame)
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
                    last_faces = self._adjust_faces(faces)

                result = self.censor.censor_faces(frame, last_faces)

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

                cv2.imshow("ML Face Censor - Real-time", result)
                frame_idx += 1

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

    def show_statistics(self):
        """Display feedback statistics"""
        stats = self.feedback.get_statistics()
        params = self.feedback.get_learned_parameters()
        
        print("\n" + "=" * 50)
        print("FEEDBACK STATISTICS")
        print("=" * 50)
        print(f"Total feedback entries: {stats['total_feedback']}")
        print(f"Correct detections: {stats['correct_detections']}")
        print(f"Incorrect detections: {stats['incorrect_detections']}")
        print(f"False positives: {stats['false_positives']}")
        print(f"Missed detections: {stats['missed_detections']}")
        print(f"Accuracy: {stats['accuracy']:.1%}")
        
        print("\n" + "-" * 50)
        print("LEARNED PARAMETERS")
        print("-" * 50)
        for key, value in params.items():
            print(f"  {key}: {value}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="ML Face Censor - Detect and censor faces in images"
    )
    
    parser.add_argument(
        "--image", "-i",
        type=str,
        help="Path to a single image to process"
    )
    
    parser.add_argument(
        "--folder", "-f",
        type=str,
        help="Path to a folder of images to process"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output path (file for single image, folder for batch)"
    )
    
    parser.add_argument(
        "--method", "-m",
        type=str,
        choices=["black", "blur", "pixelate"],
        default="black",
        help="Censoring method (default: black)"
    )
    
    parser.add_argument(
        "--dnn",
        action="store_true",
        help="Use DNN model for detection (more accurate but slower)"
    )
    
    parser.add_argument(
        "--preview", "-p",
        action="store_true",
        help="Show preview before processing"
    )
    
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enable interactive feedback mode"
    )
    
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show feedback statistics"
    )
    
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset learned parameters to defaults"
    )

    parser.add_argument(
        "--video", "-v",
        type=str,
        help="Path to a video file to process"
    )

    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Run live webcam censoring in real time"
    )

    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera index for realtime mode (default: 0)"
    )

    parser.add_argument(
        "--detect-every",
        type=int,
        default=2,
        help="Run face detection every N frames for video/realtime (default: 2)"
    )

    parser.add_argument(
        "--resize-width",
        type=int,
        default=640,
        help="Resize frame width for detection speed, 0 keeps original size (default: 640)"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose/debug logging"
    )
    
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Create app instance
    app = FaceCensorApp(use_dnn=args.dnn, censor_method=args.method)
    
    # Handle commands
    if args.stats:
        app.show_statistics()
        return
    
    if args.reset:
        app.feedback.reset_parameters()
        print("✓ Learned parameters reset to defaults")
        return
    
    if args.image:
        app.process_image(
            args.image,
            args.output,
            preview=args.preview,
            interactive=args.interactive
        )
    elif args.folder:
        app.process_folder(args.folder, args.output)
    elif args.video:
        app.process_video(
            args.video,
            args.output,
            detect_every_n_frames=args.detect_every,
            resize_width=args.resize_width,
        )
    elif args.realtime:
        app.process_realtime(
            camera_index=args.camera_index,
            detect_every_n_frames=args.detect_every,
            resize_width=args.resize_width,
        )
    else:
        parser.print_help()
        print("\nExamples:")
        print("  python main.py --image photo.jpg")
        print("  python main.py --image photo.jpg --method blur --preview")
        print("  python main.py --folder ./photos --output ./censored")
        print("  python main.py --image photo.jpg --interactive")
        print("  python main.py --video clip.mp4 --method blur")
        print("  python main.py --realtime --method pixelate")
        print("  python main.py --stats")


if __name__ == "__main__":
    main()
