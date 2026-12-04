# Grinding Vision

Python package for plate detection, paint segmentation, calibration, and optional ROS 2 publishing.

## Package layout

```text
grinding-project/
├── pyproject.toml
├── README.md
├── config/
│   └── calibration_config.json       # created/updated by the legacy ROS settings UI
├── calibrations/                     # named paint calibration JSON files
├── plate_dataset/                    # sample images
├── scripts/
│   ├── launch_calibration.py
│   ├── load_calibration.py
│   └── ros_publisher.py
├── example_integration.py
└── src/
    └── grinding/
        ├── __init__.py                # stable public API
        ├── config.py                  # package defaults and project paths
        ├── detection/                 # plate, paint, camera, visualization, filters
        ├── calibration/               # calibration image pipeline and persistence
        ├── gui/                       # Tkinter UI and multiprocessing workers
        └── ros/                       # optional ROS 2 integration
```

## Install

Use Python 3.10 or newer. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The package is installed in editable mode. Imports no longer depend on launching Python from a particular subdirectory.

## Launch calibration

```bash
grinding-calibrate
```

Or:

```bash
python scripts/launch_calibration.py
```

Named calibration files are stored in `calibrations/`.

## Apply a saved calibration

```bash
grinding-load-calibration --calibration example_calibration --image plate_dataset/image_00022.jpg
```

Optional output directory:

```bash
grinding-load-calibration --calibration example_calibration --image plate_dataset/image_00022.jpg --output-dir output
```

## Reusable API

```python
import cv2
from grinding import (
    create_paint_mask,
    load_calibration,
    extract_polygons,
    draw_polygons,
)

plate = cv2.imread("plate_dataset/image_00022.jpg")
calibration = load_calibration("example_calibration")
mask = create_paint_mask(plate, calibration)
polygons = extract_polygons(mask, min_area=1, epsilon_ratio=0.01)
result = draw_polygons(plate, polygons)
```

The top-level `grinding` package is the supported public import facade. Internal modules can also be imported explicitly, for example `from grinding.calibration.pipeline import create_paint_mask`.

## Camera example

```bash
python example_integration.py 0
python example_integration.py path/to/video.mp4 --mode contrast
python example_integration.py path/to/image.jpg
```

Press `ESC` to stop. The `CameraSim` class handles image, video, and camera sources through the same API.

## Optional ROS 2 integration

The ROS publisher requires a sourced ROS 2 environment that provides `rclpy`, `sensor_msgs`, `std_msgs`, and `cv_bridge`. These are intentionally not installed through the Python package dependencies.

```bash
source /opt/ros/<your_ros_distribution>/setup.bash
python -m pip install -e .
grinding-ros-publisher
```

The camera ROS interface is also optional: importing `grinding` does not require ROS 2. `CameraROS` raises a clear `ImportError` only when instantiated without ROS 2 dependencies.

## Import migration

| Old import | New import |
|---|---|
| `from src import create_paint_mask` | `from grinding import create_paint_mask` |
| `from src.selection_tool import PaintCalibrationApp` | `from grinding.gui.calibration import PaintCalibrationApp` |
| `from src.detection import CameraSim` | `from grinding import CameraSim` or `from grinding.detection import CameraSim` |
| `from src.detection.paint import detect_paint` | `from grinding.detection.paint import detect_paint` |
| `from src.calibration_config import load_values` | `from grinding.calibration.ros_settings import load_values` |
| old `src/detection/detection.py` functions | `from grinding.detection.legacy import ...` |

Do not import from the old `src` package. Use the `grinding` public API or an explicit submodule path.

## Notes on preserved legacy code

- `grinding.detection.legacy` keeps the older intensity-range detection functions separate from the current paint-detection pipeline.
- `grinding.gui.legacy_calibration_ui` retains the separate legacy calibration UI.
- The old example referenced `filter_kmeans_augmented`, which is not implemented in the uploaded source. The replacement example uses the existing `detect_paint` pipeline instead.
- Detection algorithms were moved without intentionally changing their thresholds or processing steps. The ROS publisher imports were corrected to use the plate detector that returns the `found/corners` result it expects.
