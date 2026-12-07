# Grinding Vision

Python package for plate detection, paint segmentation, image processing, calibration, and optional ROS 2 integration.

The package provides a modular vision architecture where different detection methods share the same processing pipeline and output format.

## Project structure

```text
grinding/
├── calibrations/
│   ├── default.json
│   └── example_calibration.json
├── config/
│   └── calibration_config.json
├── docs/
│   ├── PROJECT_TREE.md
│   ├── REFACTOR_NOTES.md
│   └── uml_class_diagram.mmd
├── plate_dataset/
├── scripts/
│   ├── launch_calibration.py
│   └── load_calibration.py
├── example_integration.py
├── pyproject.toml
├── README.md
└── src/
    └── grinding/
        ├── __init__.py
        ├── config.py
        ├── calibration/
        │   ├── __init__.py
        │   ├── pipeline.py
        │   ├── ros_settings.py
        │   └── storage.py
        ├── detection/
        │   ├── __init__.py
        │   ├── camera.py
        │   ├── legacy.py
        │   ├── paint.py
        │   ├── plate.py
        │   ├── visualization.py
        │   └── filters/
        ├── gui/
        │   ├── __init__.py
        │   ├── calibration.py
        │   ├── legacy_calibration_ui.py
        │   └── workers.py
        ├── ros/
        │   ├── __init__.py
        │   └── publisher.py
        └── vision/
            ├── __init__.py
            ├── processing.py
            └── wrapper.py
```

## Installation

Python 3.10 or newer is required.

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e .
```

The package is installed in editable mode. Changes to the source code are immediately available without reinstalling the package.

Imports no longer depend on the current working directory.

## Calibration

### Launch calibration interface

Using the installed command:

```bash
grinding-calibrate
```

Or directly:

```bash
python scripts/launch_calibration.py
```

Named calibration files are stored in:

```text
calibrations/
├── default.json
└── example_calibration.json
```

### Load a saved calibration

Using the installed command:

```bash
grinding-load-calibration \
    --calibration example_calibration \
    --image plate_dataset/image_00022.jpg
```

Alternatively, run the script directly:

```bash
python scripts/load_calibration.py
```

The script loads available calibrations and applies the selected detection pipeline.

## Vision architecture

The `grinding.vision` package provides a common interface for image-processing algorithms.

The main component is `VisionWrapper`.

Its purpose is to standardize image inputs and outputs and centralize the processing steps shared by different detection methods.

### Processing pipeline

```text
Input Image
    |
    v
VisionWrapper.process()
    |
    v
Input Formatting
    |
    v
Plate Detection / ROI Cropping
    |
    v
Mask Generation
    |
    +-------------------------+
    |                         |
    v                         v
Traditional Detection    AI Detection
    |                         |
    v                         v
Paint Mask Function      AI Model
    |                         |
    +------------+------------+
                 |
                 v
            Mask Formatting
                 |
                 v
           ROI Restoration
                 |
                 v
          Polygon Extraction
                 |
                 v
          Polygon Visualization
                 |
                 v
             VisionResult
```

### VisionWrapper

`VisionWrapper` handles the common processing pipeline:

- Input image validation and formatting.
- Optional plate detection and ROI cropping.
- Mask generation through a processing function or subclass.
- Mask validation and formatting.
- Restoration of the mask to the original image dimensions.
- Polygon extraction.
- Polygon visualization.
- Standardized output generation.

The only algorithm-specific component is mask generation.

### VisionResult

All detectors return the same `VisionResult` structure.

| Attribute | Description |
|---|---|
| `image` | Processed image with polygon visualization |
| `mask` | Final binary mask in original image coordinates |
| `polygons` | Extracted polygons |
| `data` | Additional processing information, such as ROI coordinates and plate detection status |

Example:

```python
output = detector.process(image)

result_image = output.image
mask = output.mask
polygons = output.polygons
data = output.data
```

### Traditional detection

Traditional detection generates a mask using image processing and a saved calibration.

Example:

```python
from grinding.vision import PaintDetection

detector = PaintDetection(
    calibration=calibration,
    plate_crop=True,
)

output = detector.process(image)
```

### AI detection

AI-based detection can use the same wrapper.

The AI model only needs to generate a mask with the same dimensions as its input image.

The remaining operations, including polygon extraction and visualization, are handled by `VisionWrapper`.

This allows traditional and AI-based detection to share the same output interface.

## Architecture and UML

The vision architecture uses a shared processing pipeline. Detection algorithms only implement mask generation, while the wrapper handles the remaining processing steps.

### Class diagram

The class diagram shows the inheritance structure and the responsibilities of each class.

```mermaid
classDiagram
    class VisionWrapper {
        <<abstract>>
        +mask_processor: Callable
        +plate_crop: bool
        +min_area: float
        +epsilon_ratio: float
        +process(image, args, kwargs) VisionResult
        #_process_mask(image) ndarray
        -_roi_plate(image)
        -_format_input(image)
        -_format_mask(mask, shape)
        -_restore_mask(mask, shape, offset)
        -_empty_result(image)
    }

    class PaintDetection {
        +calibration
        +_process_mask(image) ndarray
    }

    class AIPlateDetection {
        +model
        +_process_mask(image) ndarray
    }

    class VisionResult {
        +image: ndarray
        +mask: ndarray
        +polygons: list
        +data: dict
    }

    VisionWrapper <|-- PaintDetection
    VisionWrapper <|-- AIPlateDetection
    VisionWrapper --> VisionResult : returns
```

### PaintDetection processing sequence

This sequence diagram illustrates how `PaintDetection` uses the inherited `process()` method and provides its own `_process_mask()` implementation.

```mermaid
sequenceDiagram
    participant User
    participant Wrapper as VisionWrapper
    participant Paint as PaintDetection
    participant Detection as Detection Functions

    User->>Wrapper: process(image)
    Wrapper->>Wrapper: _format_input(image)
    Wrapper->>Wrapper: _roi_plate(image)
    Wrapper->>Paint: _process_mask(roi_image)
    Paint->>Detection: create_paint_mask(image, calibration)
    Detection-->>Paint: mask
    Paint-->>Wrapper: mask
    Wrapper->>Wrapper: _format_mask(mask)
    Wrapper->>Wrapper: _restore_mask(mask)
    Wrapper->>Detection: extract_polygons(mask)
    Detection-->>Wrapper: polygons
    Wrapper->>Detection: draw_polygons(image, polygons)
    Detection-->>Wrapper: result image
    Wrapper-->>User: VisionResult
```

### Design principle

All detection implementations share the same output structure:

- `image`: processed image with polygon visualization.
- `mask`: final binary mask.
- `polygons`: extracted polygon data.
- `data`: additional processing information.

To implement a new detection method, inherit from `VisionWrapper` and override `_process_mask()`. The rest of the pipeline is reused automatically.

## Python API

The top-level `grinding` package provides the public API for commonly used functionality.

### Calibration and paint detection

```python
import cv2

from grinding import (
    load_calibration,
    create_paint_mask,
    extract_polygons,
    draw_polygons,
)

image = cv2.imread("plate_dataset/image_00022.jpg")

calibration = load_calibration("example_calibration")

mask = create_paint_mask(
    image,
    calibration,
)

polygons = extract_polygons(
    mask,
    min_area=1,
    epsilon_ratio=0.01,
)

result = draw_polygons(
    image.copy(),
    polygons,
)
```

### Explicit module imports

Modules can also be imported directly:

```python
from grinding.calibration import load_calibration
from grinding.detection import create_paint_mask
from grinding.vision import VisionWrapper, VisionResult
```

The `grinding` package is the supported import root. Avoid importing from the old `src` package.

## Camera integration

The `CameraSim` class provides a common interface for image, video, and camera sources.

Run the integration example:

```bash
python example_integration.py 0
```

Using a video:

```bash
python example_integration.py path/to/video.mp4 --mode contrast
```

Using an image:

```bash
python example_integration.py path/to/image.jpg
```

Press `ESC` to stop the application.

## Optional ROS 2 integration

ROS 2 support is separated from the main vision package.

The ROS publisher requires a sourced ROS 2 environment providing:

- `rclpy`
- `sensor_msgs`
- `std_msgs`
- `cv_bridge`

These dependencies are intentionally not installed through the standard Python package dependencies.

Source your ROS 2 environment:

```bash
source /opt/ros/<your_ros_distribution>/setup.bash
```

Install the package:

```bash
python -m pip install -e .
```

The ROS integration is available through:

```python
from grinding.ros import publisher
```

The main `grinding` package does not require ROS 2 just to import its standard detection and calibration functionality.

## Import migration

| Old import | New import |
|---|---|
| `from src import create_paint_mask` | `from grinding import create_paint_mask` |
| `from src.selection_tool import PaintCalibrationApp` | `from grinding.gui.calibration import PaintCalibrationApp` |
| `from src.detection import CameraSim` | `from grinding import CameraSim` or `from grinding.detection import CameraSim` |
| `from src.detection.paint import detect_paint` | `from grinding.detection.paint import detect_paint` |
| `from src.calibration_config import load_values` | `from grinding.calibration.ros_settings import load_values` |
| Old detection functions | `from grinding.detection.legacy import ...` |

## Development notes

- `grinding.detection` contains the detection algorithms, camera handling, visualization, and filters.
- `grinding.calibration` contains calibration processing, loading, and persistence.
- `grinding.gui` contains the calibration interface and its workers.
- `grinding.vision` contains the reusable vision wrapper and standardized processing pipeline.
- `grinding.ros` contains optional ROS 2 integration.
- `grinding.detection.legacy` preserves older intensity-range detection functionality.
- `grinding.gui.legacy_calibration_ui` preserves the separate legacy calibration interface.

Generated files such as `__pycache__` and `*.egg-info` are installation/runtime artifacts and do not belong in the documented source structure.
