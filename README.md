# Grinding Detection

A simple computer vision pipeline for grinding detection, supporting **live cameras**, **images**, and **videos**.

The library provides:

- A threaded camera interface (`CameraSim`)
- A configurable image-processing pipeline
- Access to the original frame, processed visualization, and binary detection mask
- Reusable image-processing filters
- A ROS2 publisher example for integration with other systems

---

# Project Structure

```text
.
├── example_integration.py
├── README.md
├── ressources/
│
└── src/
    ├── detection/
    │   ├── camera.py
    │   ├── detection.py
    │   └── filter/
    │
    └── ros_publisher.py
```

---

# Installation

Make sure the required Python dependencies are installed before running the examples.

The project should be run from its root directory so that the `src` and `ressources` paths resolve correctly.

---

# Camera Usage

The `CameraSim` class provides a common interface for processing images, video files, and live camera streams.

## Image

```python
from detection import CameraSim
from detection.detection import filter_kmeans_augmented

cam = CameraSim("ressources/image.png")

cam.start(
    filter_kmeans_augmented,
    cluster=1,
    K=4,
    max_component=1400,
)
```

## Video

```python
cam = CameraSim("ressources/video.mp4")

cam.start(
    filter_kmeans_augmented,
    cluster=1,
    K=4,
    max_component=1400,
)
```

## Live Camera

Pass the camera device index to use a live camera.

```python
cam = CameraSim(0)

cam.start(
    filter_kmeans_augmented,
    cluster=1,
    K=4,
    max_component=1400,
)
```

---

# Retrieving Results

Image processing runs in a background thread. You can retrieve the latest results at any time without managing the processing loop yourself.

```python
frame = cam.get_frame()      # Original image
display = cam.get_display()  # Colored detection visualization
mask = cam.get_mask()        # Binary detection mask
```

The mask represents the detected grinding area.

---

# Display Example

The following example continuously displays the processed visualization:

```python
import cv2

while True:
    frame = cam.get_frame()
    display = cam.get_display()
    mask = cam.get_mask()

    if display is not None:
        cv2.imshow("Detection", display)

    if cv2.waitKey(1) == 27:
        break

cam.stop()
cv2.destroyAllWindows()
```

Press `ESC` to stop the display loop.

---

# Filters

The `src/detection/filter/` directory contains reusable image-processing modules, including:

- Background removal
- Color filtering
- KMeans segmentation
- Morphological operations
- Largest connected-component extraction
- Contour extraction
- Gradient filtering
- LAB filtering

These filters are combined inside `filter_kmeans_augmented()` to generate the final detection mask.

The pipeline parameters can be adjusted when calling `cam.start()`.

---

# ROS2 Publisher

The ROS2 integration example is available in:

```text
src/ros_publisher.py
```

It publishes detection results as ROS2 topics at approximately **30 Hz**.

| Topic | Type | Description |
|---|---|---|
| `/detection/cam` | `sensor_msgs/Image` | Original camera frame |
| `/detection/plate_contour` | `sensor_msgs/Image` | Detection visualization |
| `/detection/mask` | `std_msgs/UInt8MultiArray` | Binary detection mask (0/1) |

The binary mask is published as a flattened matrix, with its dimensions stored in the message's `layout` field.

---

# Example Integration

A complete Python usage example is available in:

```text
example_integration.py
```

It demonstrates how to initialize the camera interface, start the detection pipeline, and retrieve the processing results.

For ROS2 integration, refer to:

```text
src/ros_publisher.py
```
```
