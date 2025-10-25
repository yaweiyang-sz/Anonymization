import cv2
import numpy as np
from abc import ABC, abstractmethod


class BaseAlgorithm(ABC):
    """Base class for all background subtraction algorithms"""
    
    @abstractmethod
    def process_frame(self, frame):
        """Process a single frame to remove moving objects"""
        pass
    
    @abstractmethod
    def reset(self):
        """Reset the algorithm state"""
        pass
    
    @abstractmethod
    def get_name(self):
        """Get the algorithm name"""
        pass


class WeightedAverageAlgorithm(BaseAlgorithm):
    """Weighted average background subtraction algorithm"""
    
    def __init__(self, learning_rate=0.01, threshold=25):
        self.learning_rate = learning_rate
        self.threshold = threshold
        self.background_model = None
        self.background_updated = False
    
    def process_frame(self, frame):
        """Process frame using weighted average background subtraction"""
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
    
    def reset(self):
        """Reset the background model"""
        self.background_model = None
        self.background_updated = False
    
    def get_name(self):
        return "Weighted Average"


class MOG2Algorithm(BaseAlgorithm):
    """MOG2 background subtraction algorithm from OpenCV"""
    
    def __init__(self, history=500, var_threshold=16, detect_shadows=True):
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, 
            varThreshold=var_threshold, 
            detectShadows=detect_shadows
        )
        self.background_model = None
    
    def process_frame(self, frame):
        """Process frame using MOG2 algorithm"""
        # Apply MOG2 background subtraction
        fg_mask = self.background_subtractor.apply(frame)
        
        # Remove shadows (set to 127 in MOG2)
        if self.background_subtractor.getDetectShadows():
            fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)[1]
        
        # Remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Get background model for replacement
        background_model = self.background_subtractor.getBackgroundImage()
        if background_model is None:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), fg_mask
        
        # Replace moving objects with background
        result = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        background_rgb = cv2.cvtColor(background_model, cv2.COLOR_BGR2RGB)
        
        # Replace moving objects (where mask is white) with background
        moving_objects_mask = fg_mask > 0
        result[moving_objects_mask] = background_rgb[moving_objects_mask]
        
        return result, fg_mask
    
    def reset(self):
        """Reset the MOG2 model"""
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, 
            varThreshold=16, 
            detectShadows=True
        )
        self.background_model = None
    
    def get_name(self):
        return "MOG2"


class KNNAlgorithm(BaseAlgorithm):
    """KNN background subtraction algorithm from OpenCV"""
    
    def __init__(self, history=500, dist2_threshold=400, detect_shadows=True):
        self.background_subtractor = cv2.createBackgroundSubtractorKNN(
            history=history,
            dist2Threshold=dist2_threshold,
            detectShadows=detect_shadows
        )
    
    def process_frame(self, frame):
        """Process frame using KNN algorithm"""
        # Apply KNN background subtraction
        fg_mask = self.background_subtractor.apply(frame)
        
        # Remove shadows (set to 127 in KNN)
        if self.background_subtractor.getDetectShadows():
            fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)[1]
        
        # Remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Get background model for replacement
        background_model = self.background_subtractor.getBackgroundImage()
        if background_model is None:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), fg_mask
        
        # Replace moving objects with background
        result = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        background_rgb = cv2.cvtColor(background_model, cv2.COLOR_BGR2RGB)
        
        # Replace moving objects (where mask is white) with background
        moving_objects_mask = fg_mask > 0
        result[moving_objects_mask] = background_rgb[moving_objects_mask]
        
        return result, fg_mask
    
    def reset(self):
        """Reset the KNN model"""
        self.background_subtractor = cv2.createBackgroundSubtractorKNN(
            history=500,
            dist2Threshold=400,
            detectShadows=True
        )
    
    def get_name(self):
        return "KNN"


class AlgorithmManager:
    """Manager class to handle multiple algorithms"""
    
    def __init__(self):
        self.algorithms = {
            "Weighted Average": WeightedAverageAlgorithm(),
            "MOG2": MOG2Algorithm(),
            "KNN": KNNAlgorithm()
        }
        self.current_algorithm = "Weighted Average"
    
    def get_algorithm_names(self):
        """Get list of available algorithm names"""
        return list(self.algorithms.keys())
    
    def set_algorithm(self, algorithm_name):
        """Set the current algorithm"""
        if algorithm_name in self.algorithms:
            self.current_algorithm = algorithm_name
            return True
        return False
    
    def get_current_algorithm(self):
        """Get the current algorithm instance"""
        return self.algorithms[self.current_algorithm]
    
    def process_frame(self, frame):
        """Process frame using current algorithm"""
        algorithm = self.get_current_algorithm()
        return algorithm.process_frame(frame)
    
    def reset_current_algorithm(self):
        """Reset the current algorithm"""
        algorithm = self.get_current_algorithm()
        algorithm.reset()
    
    def get_current_algorithm_name(self):
        """Get name of current algorithm"""
        return self.current_algorithm
