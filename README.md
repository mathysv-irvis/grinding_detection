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
        ├── detection/
        ├── gui/
        ├── ros/
        └── vision/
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
        +mask_processor : Callable
        +plate_crop : bool
        +process(image, args, kwargs) : VisionResult
        #_process_mask(image) : ndarray
    }

    class PaintDetection {
        +calibration
        +_process_mask(image) : ndarray
    }

    class AIPlateDetection {
        +model
        +_process_mask(image) : ndarray
    }

    class VisionResult {
        +image : ndarray
        +mask : ndarray
        +polygons : list
        +data : dict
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
```

### Explicit module imports

Modules can also be imported directly:

```python
from grinding.calibration import load_calibration
from grinding.detection import create_paint_mask
from grinding.vision import VisionWrapper, VisionResult
```

The `grinding` package is the supported import root. Avoid importing from the old `src` package.

