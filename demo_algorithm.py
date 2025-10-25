#!/usr/bin/env python3
"""
Demo script showing the moving object removal algorithm in action.
This script demonstrates the core algorithm without the GUI.
"""

import cv2
import numpy as np
import time

class MovingObjectRemover:
    """Core algorithm for removing moving objects from video"""
    
    def __init__(self, learning_rate=0.01, threshold=25):
        """
        Initialize the moving object remover
        
        Args:
            learning_rate: How quickly the background model adapts (0.0-1.0)
            threshold: Sensitivity for detecting movement (0-255)
        """
        self.learning_rate = learning_rate
        self.threshold = threshold
        self.background_model = None
        self.background_updated = False
        
    def process_frame(self, frame):
        """
        Process a single frame to remove moving objects
        
        Args:
            frame: Input frame in BGR format
            
        Returns:
            processed_frame: Frame with moving objects removed
            mask: Binary mask showing detected moving objects
        """
        # Convert to RGB for processing
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Initialize background model if needed
        if self.background_model is None:
            self.background_model = frame_rgb.copy().astype(np.float32)
            return frame_rgb, np.zeros(frame_rgb.shape[:2], dtype=np.uint8)
        
        # Update background model gradually
        cv2.accumulateWeighted(frame_rgb, self.background_model, self.learning_rate)
        self.background_updated = True
        
        # Calculate absolute difference
        diff = cv2.absdiff(frame_rgb, self.background_model.astype(np.uint8))
        
        # Convert to grayscale and threshold
        gray_diff = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray_diff, self.threshold, 255, cv2.THRESH_BINARY)
        
        # Remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Create result frame - replace moving objects with background
        result = frame_rgb.copy()
        background_uint8 = self.background_model.astype(np.uint8)
        
        # Replace moving objects (where mask is white) with background
        moving_objects_mask = mask > 0
        result[moving_objects_mask] = background_uint8[moving_objects_mask]
        
        return result, mask
    
    def reset_background(self):
        """Reset the background model"""
        self.background_model = None
        self.background_updated = False


def demo_webcam():
    """Demo using webcam feed"""
    print("Starting webcam demo...")
    print("Press 'q' to quit, 'r' to reset background model")
    
    remover = MovingObjectRemover()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frame
        processed_frame, mask = remover.process_frame(frame)
        
        # Convert back to BGR for display
        processed_bgr = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)
        
        # Display results
        cv2.imshow('Original', frame)
        cv2.imshow('Moving Objects Removed', processed_bgr)
        cv2.imshow('Detection Mask', mask)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            remover.reset_background()
            print("Background model reset")
    
    cap.release()
    cv2.destroyAllWindows()


def demo_video_file(video_path):
    """Demo using a video file"""
    print(f"Starting video file demo: {video_path}")
    print("Press 'q' to quit, 'r' to reset background model")
    
    remover = MovingObjectRemover()
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            # Loop video
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        
        # Process frame
        processed_frame, mask = remover.process_frame(frame)
        
        # Convert back to BGR for display
        processed_bgr = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)
        
        # Display results
        cv2.imshow('Original', frame)
        cv2.imshow('Moving Objects Removed', processed_bgr)
        cv2.imshow('Detection Mask', mask)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            remover.reset_background()
            print("Background model reset")
    
    cap.release()
    cv2.destroyAllWindows()


def main():
    """Main demo function"""
    print("Moving Object Removal Algorithm Demo")
    print("=" * 50)
    print("1. Webcam demo")
    print("2. Video file demo")
    print("3. Exit")
    
    choice = input("\nSelect demo type (1-3): ").strip()
    
    if choice == '1':
        demo_webcam()
    elif choice == '2':
        video_path = input("Enter video file path: ").strip()
        demo_video_file(video_path)
    elif choice == '3':
        print("Exiting...")
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
