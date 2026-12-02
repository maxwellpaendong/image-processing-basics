# Image Processing Basics

Collection of image processing assignments from the **Computer Vision** course (Universitas Udayana), most with a simple Tkinter GUI.

| File | Topic |
|---|---|
| `operasi_titik.py`, `operasi_titik_ui.py` | Point operations: bit depth, resolution, intensity histogram, manual rotation |
| `operasicitra2.py`, `operasi_citra_2_rgb.py` | Brightness, contrast, flipping, free rotation and Robert edge detection (grayscale and RGB) |
| `project2.py` | Image operations on RGB images (group 04 assignment) |
| `project3.py` | Morphological operations and skeletonization |
| `Hough.py` | Line and circle detection with the Hough transform |
| `deteksi_objek_fix.py` | Object measurement using a ruler as reference |
| `deteksi_objek_jarak.py` | Object detection and distance estimation |
| `UAS.py` | Image resizing / pixelation experiment (group work with Ray Simbolon and I Gede Erwan Widi Separsa) |

Many operations (rotation, brightness, contrast, edge detection) are written manually with loops to show the formulas behind them.

## How to run
```bash
pip install numpy pillow opencv-python matplotlib scikit-image
python operasi_titik_ui.py
```
Some scripts expect an image file (for example `gambar.jpg`) in the same folder.

**Tech:** Python, NumPy, Pillow, OpenCV, scikit-image, Tkinter
