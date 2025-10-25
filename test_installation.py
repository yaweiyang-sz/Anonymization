#!/usr/bin/env python3
"""
Test script to verify that all dependencies are installed correctly
and the video anonymizer application can run properly.
"""

import sys
import importlib

def test_imports():
    """Test if all required packages can be imported"""
    packages = [
        'cv2',
        'tkinter',
        'PIL',
        'numpy',
        'threading',
        'time'
    ]
    
    print("Testing package imports...")
    failed_imports = []
    
    for package in packages:
        try:
            if package == 'PIL':
                importlib.import_module('PIL.Image')
                importlib.import_module('PIL.ImageTk')
            else:
                importlib.import_module(package)
            print(f"✓ {package} - OK")
        except ImportError as e:
            print(f"✗ {package} - FAILED: {e}")
            failed_imports.append(package)
    
    return failed_imports

def test_opencv_functionality():
    """Test basic OpenCV functionality"""
    print("\nTesting OpenCV functionality...")
    try:
        # Test if OpenCV can create a simple image
        import cv2
        import numpy as np
        
        # Create a test image
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(test_image, (10, 10), (90, 90), (255, 0, 0), 2)
        
        # Test background subtractor creation
        bg_subtractor = cv2.createBackgroundSubtractorMOG2()
        
        print("✓ OpenCV basic functionality - OK")
        return True
    except Exception as e:
        print(f"✗ OpenCV functionality test failed: {e}")
        return False

def test_pil_functionality():
    """Test PIL/Pillow functionality"""
    print("\nTesting PIL/Pillow functionality...")
    try:
        from PIL import Image
        import numpy as np
        
        # Create a test image
        test_array = np.zeros((100, 100, 3), dtype=np.uint8)
        test_image = Image.fromarray(test_array)
        
        # Test thumbnail creation
        test_image.thumbnail((50, 50))
        
        print("✓ PIL/Pillow functionality - OK")
        return True
    except Exception as e:
        print(f"✗ PIL/Pillow functionality test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("Video Anonymizer - Installation Test")
    print("=" * 50)
    
    # Check Python version
    print(f"Python version: {sys.version}")
    
    # Test imports
    failed_imports = test_imports()
    
    # Test functionality
    opencv_ok = test_opencv_functionality()
    pil_ok = test_pil_functionality()
    
    # Summary
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    if not failed_imports and opencv_ok and pil_ok:
        print("✓ All tests passed! The application should run correctly.")
        print("\nTo run the application:")
        print("  python video_anonymizer.py")
    else:
        print("✗ Some tests failed:")
        if failed_imports:
            print(f"  - Missing packages: {', '.join(failed_imports)}")
            print("  Install missing packages with: pip install -r requirements.txt")
        if not opencv_ok:
            print("  - OpenCV functionality issues")
        if not pil_ok:
            print("  - PIL/Pillow functionality issues")
        
        print("\nPlease fix the issues above before running the application.")

if __name__ == "__main__":
    main()
