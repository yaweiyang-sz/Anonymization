import cv2
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import numpy as np
import threading
import time
import os
import warnings
from algorithms import AlgorithmManager

# Suppress FFmpeg warnings that don't affect functionality
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'loglevel;quiet'
warnings.filterwarnings('ignore', category=UserWarning)


class VideoAnonymizer:
    def __init__(self, root):
        self.root = root
        self.root.title("Video Anonymizer - Remove Moving Objects")
        self.root.geometry("800x650")
        
        # Video variables
        self.video_capture = None
        self.current_frame = None
        self.is_playing = False
        self.video_path = None
        
        # Algorithm manager
        self.algorithm_manager = AlgorithmManager()
        self.remove_objects_enabled = False
        
        # Create GUI
        self.create_widgets()
        
    def create_widgets(self):
        """Create the main GUI layout"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)  # Video display gets the weight
        
        # Control buttons frame (row 0 - top)
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Load video button
        self.load_btn = ttk.Button(
            control_frame, 
            text="Load Video", 
            command=self.load_video
        )
        self.load_btn.grid(row=0, column=0, padx=(0, 10))
        
        # Play/Pause button
        self.play_btn = ttk.Button(
            control_frame,
            text="Play",
            command=self.toggle_playback,
            state="disabled"
        )
        self.play_btn.grid(row=0, column=1, padx=(0, 10))
        
        # Remove Objects toggle
        self.remove_objects_var = tk.BooleanVar()
        self.remove_objects_btn = ttk.Checkbutton(
            control_frame,
            text="Remove Moving Objects",
            variable=self.remove_objects_var,
            command=self.toggle_object_removal,
            state="disabled"
        )
        self.remove_objects_btn.grid(row=0, column=2, padx=(0, 10))
        
        # Algorithm selection label
        ttk.Label(control_frame, text="Algorithm:").grid(row=0, column=3, padx=(10, 5))
        
        # Algorithm selection dropdown
        self.algorithm_var = tk.StringVar(value=self.algorithm_manager.get_current_algorithm_name())
        self.algorithm_combo = ttk.Combobox(
            control_frame,
            textvariable=self.algorithm_var,
            values=self.algorithm_manager.get_algorithm_names(),
            state="readonly",
            width=15
        )
        self.algorithm_combo.grid(row=0, column=4, padx=(0, 10))
        self.algorithm_combo.bind('<<ComboboxSelected>>', self.on_algorithm_change)
        
        # Reset algorithm button
        self.reset_btn = ttk.Button(
            control_frame,
            text="Reset Algorithm",
            command=self.reset_algorithm,
            state="disabled"
        )
        self.reset_btn.grid(row=0, column=5, padx=(0, 10))
        
        # Status label frame (row 1 - separate row)
        status_frame = ttk.Frame(main_frame)
        status_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        self.status_label = ttk.Label(status_frame, text="No video loaded")
        self.status_label.grid(row=0, column=0, sticky=(tk.W, tk.E))
        status_frame.columnconfigure(0, weight=1)
        
        # Video display frame (row 2 - main area)
        self.video_frame = ttk.Label(main_frame, background="black")
        self.video_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Algorithm info frame (row 3 - bottom)
        info_frame = ttk.LabelFrame(main_frame, text="Algorithm Information", padding="5")
        info_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        self.algorithm_info = ttk.Label(
            info_frame, 
            text="Select an algorithm from the dropdown menu. Toggle 'Remove Moving Objects' to enable/disable processing.",
            wraplength=700
        )
        self.algorithm_info.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
    def on_algorithm_change(self, event):
        """Handle algorithm selection change"""
        selected_algorithm = self.algorithm_var.get()
        if self.algorithm_manager.set_algorithm(selected_algorithm):
            self.status_label.config(text=f"Algorithm changed to: {selected_algorithm}")
            self.update_algorithm_info()
            # Reset the algorithm when changing
            self.algorithm_manager.reset_current_algorithm()
    
    def update_algorithm_info(self):
        """Update algorithm information display"""
        current_algorithm = self.algorithm_manager.get_current_algorithm_name()
        info_text = f"Current Algorithm: {current_algorithm}\n"
        
        if current_algorithm == "Weighted Average":
            info_text += "Uses weighted averaging to create background model. Good for stable scenes."
        elif current_algorithm == "MOG2":
            info_text += "Gaussian Mixture-based Background/Foreground Segmentation. Robust to lighting changes."
        elif current_algorithm == "KNN":
            info_text += "K-Nearest Neighbors-based background subtraction. Good for dynamic backgrounds."
        
        self.algorithm_info.config(text=info_text)
    
    def load_video(self):
        """Load a video file"""
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.video_path = file_path
            self.video_capture = cv2.VideoCapture(file_path)
            
            if self.video_capture.isOpened():
                self.status_label.config(text=f"Loaded: {file_path.split('/')[-1]}")
                self.play_btn.config(state="normal")
                self.remove_objects_btn.config(state="normal")
                self.reset_btn.config(state="normal")
                
                # Reset algorithm
                self.algorithm_manager.reset_current_algorithm()
                self.update_algorithm_info()
                
                # Start video playback
                self.is_playing = True
                self.play_btn.config(text="Pause")
                self.start_video_playback()
            else:
                self.status_label.config(text="Error: Could not open video file")
    
    def toggle_playback(self):
        """Toggle video playback"""
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.play_btn.config(text="Pause")
            if self.video_capture:
                self.start_video_playback()
        else:
            self.play_btn.config(text="Play")
    
    def toggle_object_removal(self):
        """Toggle moving object removal"""
        self.remove_objects_enabled = self.remove_objects_var.get()
        status = "enabled" if self.remove_objects_enabled else "disabled"
        algorithm_name = self.algorithm_manager.get_current_algorithm_name()
        self.status_label.config(text=f"Moving object removal {status} ({algorithm_name})")
        
        # Reset algorithm when enabling
        if self.remove_objects_enabled:
            self.algorithm_manager.reset_current_algorithm()
    
    def reset_algorithm(self):
        """Reset the current algorithm"""
        self.algorithm_manager.reset_current_algorithm()
        self.status_label.config(text="Algorithm reset")
    
    def start_video_playback(self):
        """Start video playback in a separate thread"""
        if self.video_capture and self.is_playing:
            thread = threading.Thread(target=self._video_loop, daemon=True)
            thread.start()
    
    def _video_loop(self):
        """Main video processing loop"""
        while self.is_playing and self.video_capture and self.video_capture.isOpened():
            ret, frame = self.video_capture.read()
            
            if not ret:
                # Loop video
                self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            
            # Process frame
            processed_frame = self.process_frame(frame)
            
            # Update display
            self.update_display(processed_frame)
            
            # Control playback speed
            time.sleep(0.03)  # ~30 FPS
    
    def process_frame(self, frame):
        """Process a single frame with optional moving object removal"""
        if not self.remove_objects_enabled:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Use algorithm manager to process frame
        processed_frame, _ = self.algorithm_manager.process_frame(frame)
        return processed_frame
    
    def update_display(self, frame):
        """Update the video display with the processed frame"""
        # Convert frame to PhotoImage
        if len(frame.shape) == 3:
            # RGB frame
            image = Image.fromarray(frame)
        else:
            # Grayscale frame (shouldn't happen with our processing)
            image = Image.fromarray(frame)
        
        # Resize to fit display
        display_width = 780
        display_height = 500
        image.thumbnail((display_width, display_height), Image.Resampling.LANCZOS)
        
        photo = ImageTk.PhotoImage(image)
        
        # Update in main thread
        self.root.after(0, self._update_display_callback, photo)
    
    def _update_display_callback(self, photo):
        """Callback to update display in main thread"""
        if self.video_frame:
            self.video_frame.configure(image=photo)
            self.video_frame.image = photo  # Keep a reference
    
    def cleanup(self):
        """Clean up resources"""
        self.is_playing = False
        if self.video_capture:
            self.video_capture.release()


def main():
    root = tk.Tk()
    app = VideoAnonymizer(root)
    
    # Handle window close
    def on_closing():
        app.cleanup()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
