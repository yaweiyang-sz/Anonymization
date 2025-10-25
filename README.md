# Video Anonymizer - Remove Moving Objects

A Python application with a simple GUI that allows you to load videos and remove moving objects using background subtraction algorithms.

## Features

- **Simple GUI Interface**: Easy-to-use interface built with tkinter
- **Video Loading**: Support for multiple video formats (MP4, AVI, MOV, MKV, WMV)
- **Multiple Algorithms**: Three different background subtraction algorithms to choose from
- **Algorithm Selection**: Dropdown menu to select between different algorithms
- **Moving Object Removal**: Background subtraction to detect and remove moving objects
- **Toggle Controls**: 
  - Play/Pause video playback
  - Enable/Disable moving object removal
- **Continuous Looping**: Videos automatically loop when they reach the end
- **Real-time Processing**: Process videos in real-time
- **Algorithm Reset**: Reset algorithm state for fresh processing

## Requirements

- Python 3.6+
- OpenCV
- Pillow (PIL)
- tkinter (usually included with Python)

## Installation

1. Clone or download this repository
2. Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

1. Run the application:
```bash
python video_anonymizer.py
```

2. In the application:
   - Click "Load Video" to select a video file
   - Use "Play/Pause" to control video playback
   - Select algorithm from the dropdown menu (Weighted Average, MOG2, KNN)
   - Check "Remove Moving Objects" to enable the background subtraction algorithm
   - Use "Reset Algorithm" to clear the background model
   - The video will loop continuously when playing

## Available Algorithms

### 1. Weighted Average
- **Method**: Uses weighted averaging to create a background model
- **Best for**: Stable scenes with minimal lighting changes
- **Parameters**: Learning rate (0.01), Threshold (25)

### 2. MOG2 (Gaussian Mixture Model)
- **Method**: Gaussian Mixture-based Background/Foreground Segmentation
- **Best for**: Scenes with lighting changes and dynamic backgrounds
- **Parameters**: History (500 frames), Variance threshold (16)

### 3. KNN (K-Nearest Neighbors)
- **Method**: K-Nearest Neighbors-based background subtraction
- **Best for**: Dynamic backgrounds and complex scenes
- **Parameters**: History (500 frames), Distance threshold (400)

## File Structure

```
video_anonymizer/
├── video_anonymizer.py  # Main GUI application
├── algorithms.py        # Background subtraction algorithms
├── demo_algorithm.py    # Algorithm demonstration without GUI
├── test_installation.py # Installation verification script
├── requirements.txt     # Dependencies
└── README.md           # This file
```

## Troubleshooting

- If you get import errors, make sure all dependencies are installed
- For large videos, processing may be slower - consider reducing video resolution
- The algorithm works best with stable camera footage
- Moving objects are replaced with the learned background, so initial frames may show artifacts

## License

This project is open source and available under the MIT License.
