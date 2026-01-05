"""
OSC (Open Sound Control) client for VRChat avatar control.

This module sends Unified Expression parameters to VRChat via OSC protocol.
"""

import socket
import struct
import time
from typing import Dict, List, Optional, Tuple
import numpy as np


class OSCMessage:
    """
    Simple OSC message builder.
    """

    def __init__(self, address: str, *args):
        self.address = address
        self.args = args

    def build(self) -> bytes:
        """
        Build OSC message as bytes.

        Returns:
            OSC message bytes
        """
        # Build address
        address_bytes = self.address.encode('utf-8') + b'\x00'
        # Pad to multiple of 4
        address_bytes += b'\x00' * ((4 - len(address_bytes) % 4) % 4)

        # Build type tag string
        type_tags = ','
        for arg in self.args:
            if isinstance(arg, int):
                type_tags += 'i'
            elif isinstance(arg, float):
                type_tags += 'f'
            elif isinstance(arg, str):
                type_tags += 's'
            elif isinstance(arg, bool):
                type_tags += 'T' if arg else 'F'

        type_tag_bytes = type_tags.encode('utf-8') + b'\x00'
        type_tag_bytes += b'\x00' * ((4 - len(type_tag_bytes) % 4) % 4)

        # Build arguments
        arg_bytes = b''
        for arg in self.args:
            if isinstance(arg, int):
                arg_bytes += struct.pack('>i', arg)
            elif isinstance(arg, float):
                arg_bytes += struct.pack('>f', arg)
            elif isinstance(arg, str):
                s_bytes = arg.encode('utf-8') + b'\x00'
                s_bytes += b'\x00' * ((4 - len(s_bytes) % 4) % 4)
                arg_bytes += s_bytes
            elif isinstance(arg, bool):
                # True/False are encoded in type tag, no argument bytes
                pass

        return address_bytes + type_tag_bytes + arg_bytes


class VRChatOSCClient:
    """
    OSC client for sending facial expressions to VRChat.

    VRChat OSC specification:
    - Default IP: 127.0.0.1 (localhost)
    - Default Port: 9000
    - Avatar parameters: /avatar/parameters/{parameter_name}
    """

    def __init__(
        self,
        ip: str = "127.0.0.1",
        port: int = 9000,
        send_rate: int = 60  # Hz
    ):
        self.ip = ip
        self.port = port
        self.send_rate = send_rate
        self.send_interval = 1.0 / send_rate

        # Create UDP socket
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        # Last send time
        self.last_send_time = 0

        print(f"VRChat OSC Client initialized: {ip}:{port} @ {send_rate}Hz")

    def send_parameter(self, parameter_name: str, value: float):
        """
        Send a single parameter to VRChat.

        Args:
            parameter_name: Name of avatar parameter (e.g., "EyeClosedLeft")
            value: Parameter value (typically 0-1)
        """
        address = f"/avatar/parameters/{parameter_name}"
        message = OSCMessage(address, float(value))

        self.socket.sendto(message.build(), (self.ip, self.port))

    def send_multiple_parameters(self, parameters: Dict[str, float]):
        """
        Send multiple parameters to VRChat.

        Args:
            parameters: Dictionary mapping parameter names to values
        """
        for name, value in parameters.items():
            self.send_parameter(name, value)

    def send_unified_expressions(
        self,
        ue_values: np.ndarray,
        parameter_names: List[str],
        rate_limit: bool = True
    ):
        """
        Send Unified Expression values to VRChat.

        Args:
            ue_values: Array of UE parameter values
            parameter_names: List of parameter names (same order as values)
            rate_limit: Whether to enforce send rate limit
        """
        # Rate limiting
        if rate_limit:
            current_time = time.time()
            time_since_last = current_time - self.last_send_time

            if time_since_last < self.send_interval:
                time.sleep(self.send_interval - time_since_last)

        # Send all parameters
        for name, value in zip(parameter_names, ue_values):
            if not np.isnan(value):  # Skip NaN values
                self.send_parameter(name, float(value))

        self.last_send_time = time.time()

    def close(self):
        """
        Close the OSC client.
        """
        self.socket.close()
        print("VRChat OSC Client closed")


class VRChatOSCStreamer:
    """
    Streaming interface for real-time VRChat avatar control.

    Combines model inference with OSC transmission.
    """

    def __init__(
        self,
        model,
        parameter_names: List[str],
        osc_ip: str = "127.0.0.1",
        osc_port: int = 9000,
        send_rate: int = 60,
        device: str = 'cuda'
    ):
        self.model = model
        self.parameter_names = parameter_names
        self.device = device

        # Initialize OSC client
        self.osc_client = VRChatOSCClient(
            ip=osc_ip,
            port=osc_port,
            send_rate=send_rate
        )

        # Set model to eval mode
        self.model.eval()

        # Frame buffer for temporal sequences
        self.frame_buffer = []
        self.buffer_size = getattr(model, 'seq_len', 20)

        print(f"VRChat OSC Streamer initialized")
        print(f"Buffer size: {self.buffer_size} frames")

    def process_landmarks(
        self,
        landmarks: np.ndarray,
        style_level: Optional[int] = None
    ) -> np.ndarray:
        """
        Process landmarks through model and return UE values.

        Args:
            landmarks: Landmarks array (num_landmarks, 3)
            style_level: Optional style level

        Returns:
            UE values array (num_parameters,)
        """
        # Add to buffer
        self.frame_buffer.append(landmarks)

        # Keep only last buffer_size frames
        if len(self.frame_buffer) > self.buffer_size:
            self.frame_buffer = self.frame_buffer[-self.buffer_size:]

        # Pad if needed
        while len(self.frame_buffer) < self.buffer_size:
            self.frame_buffer.insert(0, landmarks)

        # Prepare input tensor
        landmarks_seq = np.array(self.frame_buffer)  # (seq_len, num_landmarks, 3)
        landmarks_tensor = torch.from_numpy(landmarks_seq).float()
        landmarks_tensor = landmarks_tensor.unsqueeze(0).to(self.device)  # (1, seq_len, num_landmarks, 3)

        # Model inference
        with torch.no_grad():
            if style_level is not None:
                style_tensor = torch.tensor([style_level], dtype=torch.long, device=self.device)
                outputs = self.model(landmarks_tensor, style_level=style_tensor)
            else:
                outputs = self.model(landmarks_tensor)

            # Get last frame predictions
            ue_values = outputs['unified_expressions'][0, -1, :].cpu().numpy()

        return ue_values

    def stream_frame(
        self,
        landmarks: np.ndarray,
        style_level: Optional[int] = None,
        send_osc: bool = True
    ) -> np.ndarray:
        """
        Process single frame and optionally send to VRChat.

        Args:
            landmarks: Landmarks array (num_landmarks, 3)
            style_level: Optional style level
            send_osc: Whether to send via OSC

        Returns:
            UE values array
        """
        # Get predictions
        ue_values = self.process_landmarks(landmarks, style_level)

        # Send via OSC
        if send_osc:
            self.osc_client.send_unified_expressions(
                ue_values,
                self.parameter_names,
                rate_limit=True
            )

        return ue_values

    def reset_buffer(self):
        """
        Reset frame buffer.
        """
        self.frame_buffer = []

    def close(self):
        """
        Close streamer and OSC client.
        """
        self.osc_client.close()


import torch  # Import at bottom to avoid circular dependency issues
