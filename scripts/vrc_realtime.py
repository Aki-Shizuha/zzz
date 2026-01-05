"""
Real-time VRChat face tracking using webcam and OSC.

Pipeline:
1. Webcam capture
2. MediaPipe face landmark detection
3. VRC Transformer prediction
4. OSC transmission to VRChat

Requirements:
- opencv-python
- mediapipe
- torch

Usage:
    python scripts/vrc_realtime.py \
        --checkpoint outputs/vrc/checkpoints/best_vrc_model.pth \
        --osc_ip 127.0.0.1 \
        --osc_port 9000 \
        --fps 60
"""

import argparse
import sys
from pathlib import Path
import time
import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    print("Error: mediapipe not installed. Install with: pip install mediapipe")
    sys.exit(1)

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.vrc_transformer import create_vrc_model
from src.model.vrc_unified_expressions import UNIFIED_EXPRESSIONS
from src.utils.osc_client import VRChatOSCStreamer


class WebcamFaceTracker:
    """
    Webcam-based face tracking with MediaPipe.
    """

    def __init__(
        self,
        camera_id: int = 0,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        self.camera_id = camera_id

        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # Initialize webcam
        self.cap = cv2.VideoCapture(camera_id)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_id}")

        # Get camera properties
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"Webcam initialized: {self.width}x{self.height}")

    def get_landmarks(self) -> tuple:
        """
        Get facial landmarks from current camera frame.

        Returns:
            Tuple of (landmarks, frame, success)
            - landmarks: (468, 3) array of 3D landmarks
            - frame: BGR image frame
            - success: bool indicating if face was detected
        """
        ret, frame = self.cap.read()

        if not ret:
            return None, frame, False

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process frame
        results = self.face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return None, frame, False

        # Extract first face landmarks
        face_landmarks = results.multi_face_landmarks[0]

        # Convert to numpy array (468, 3)
        landmarks = np.array([
            [lm.x, lm.y, lm.z]
            for lm in face_landmarks.landmark
        ], dtype=np.float32)

        return landmarks, frame, True

    def close(self):
        """Release webcam."""
        self.cap.release()
        cv2.destroyAllWindows()


class VRCRealtimeController:
    """
    Main real-time VRChat controller.
    """

    def __init__(
        self,
        checkpoint_path: str,
        osc_ip: str = "127.0.0.1",
        osc_port: int = 9000,
        camera_id: int = 0,
        target_fps: int = 60,
        style_level: int = 5,
        device: str = 'cuda',
        show_preview: bool = True
    ):
        self.target_fps = target_fps
        self.frame_time = 1.0 / target_fps
        self.style_level = style_level
        self.show_preview = show_preview

        print(f"Loading VRC model from {checkpoint_path}")

        # Load model
        checkpoint = torch.load(checkpoint_path, map_location=device)
        config = checkpoint['config']

        self.model = create_vrc_model(config['model'])
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.model.to(device)

        print(f"Model loaded: {self.model.get_num_parameters():,} parameters")

        # Initialize webcam tracker
        print(f"Initializing webcam {camera_id}")
        self.tracker = WebcamFaceTracker(camera_id=camera_id)

        # Initialize OSC streamer
        print(f"Connecting to VRChat OSC at {osc_ip}:{osc_port}")
        self.streamer = VRChatOSCStreamer(
            model=self.model,
            parameter_names=UNIFIED_EXPRESSIONS,
            osc_ip=osc_ip,
            osc_port=osc_port,
            send_rate=target_fps,
            device=device
        )

        # Performance metrics
        self.frame_count = 0
        self.fps_update_interval = 30
        self.last_fps_time = time.time()
        self.current_fps = 0

    def visualize_frame(self, frame: np.ndarray, landmarks: np.ndarray = None):
        """
        Draw visualization on frame.

        Args:
            frame: BGR image
            landmarks: Optional (468, 3) landmarks
        """
        # Draw FPS
        cv2.putText(
            frame,
            f"FPS: {self.current_fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2
        )

        # Draw style level
        cv2.putText(
            frame,
            f"Style: {self.style_level}",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2
        )

        # Draw landmarks if available
        if landmarks is not None:
            h, w = frame.shape[:2]
            for lm in landmarks:
                x = int(lm[0] * w)
                y = int(lm[1] * h)
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

        cv2.imshow('VRC Face Tracking', frame)

    def run(self):
        """
        Main loop.
        """
        print("\nStarting real-time VRChat face tracking...")
        print("Press 'q' to quit")
        print("Press '+'/'-' to adjust style level")
        print("-" * 50)

        try:
            while True:
                loop_start_time = time.time()

                # Get landmarks from webcam
                landmarks, frame, success = self.tracker.get_landmarks()

                if success:
                    # Stream to VRChat
                    ue_values = self.streamer.stream_frame(
                        landmarks,
                        style_level=self.style_level,
                        send_osc=True
                    )

                    # Visualize
                    if self.show_preview:
                        self.visualize_frame(frame, landmarks)
                else:
                    # No face detected
                    if self.show_preview:
                        cv2.putText(
                            frame,
                            "No face detected",
                            (10, frame.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2
                        )
                        self.visualize_frame(frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('+') or key == ord('='):
                    self.style_level = min(9, self.style_level + 1)
                    print(f"Style level: {self.style_level}")
                elif key == ord('-') or key == ord('_'):
                    self.style_level = max(0, self.style_level - 1)
                    print(f"Style level: {self.style_level}")

                # Update FPS
                self.frame_count += 1
                if self.frame_count % self.fps_update_interval == 0:
                    current_time = time.time()
                    elapsed = current_time - self.last_fps_time
                    self.current_fps = self.fps_update_interval / elapsed
                    self.last_fps_time = current_time

                # Frame rate limiting
                loop_time = time.time() - loop_start_time
                if loop_time < self.frame_time:
                    time.sleep(self.frame_time - loop_time)

        except KeyboardInterrupt:
            print("\nStopped by user")

        finally:
            # Cleanup
            print("Closing...")
            self.tracker.close()
            self.streamer.close()
            print("Goodbye!")


def main():
    parser = argparse.ArgumentParser(description='VRChat Real-time Face Tracking')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to VRC model checkpoint')
    parser.add_argument('--osc_ip', type=str, default='127.0.0.1',
                       help='VRChat OSC IP address')
    parser.add_argument('--osc_port', type=int, default=9000,
                       help='VRChat OSC port')
    parser.add_argument('--camera_id', type=int, default=0,
                       help='Webcam camera ID')
    parser.add_argument('--fps', type=int, default=60,
                       help='Target FPS')
    parser.add_argument('--style_level', type=int, default=5,
                       help='Initial style level (0-9)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to run on')
    parser.add_argument('--no_preview', action='store_true',
                       help='Disable preview window')

    args = parser.parse_args()

    # Create controller
    controller = VRCRealtimeController(
        checkpoint_path=args.checkpoint,
        osc_ip=args.osc_ip,
        osc_port=args.osc_port,
        camera_id=args.camera_id,
        target_fps=args.fps,
        style_level=args.style_level,
        device=args.device,
        show_preview=not args.no_preview
    )

    # Run
    controller.run()


if __name__ == '__main__':
    main()
