# Refactor notes

## Decisions

- The installable import root is now `grinding`, located under `src/grinding/`.
- `grinding/__init__.py` is the stable public facade. Internal callers should use package-relative imports.
- Plate/paint algorithms are separated from calibration persistence and the Tkinter UI.
- Multiprocessing entry points are isolated in `grinding.gui.workers`.
- The old intensity-label pipeline is retained in `grinding.detection.legacy` rather than merged into the newer calibrated segmentation pipeline.
- The old separate calibration UI remains available as `grinding.gui.legacy_calibration_ui`.
- ROS 2 publisher code is isolated in `grinding.ros.publisher`; ordinary package imports do not require ROS 2.
- The filter folder is now named `detection/filters` and keeps the original filter functions.

## Important API distinction

There are two different plate detectors in the source history:

- `grinding.detect_plate(image)` is the calibrated GUI detector and returns a dictionary containing `found`, `mask`, `corners`, and `contour`.
- `grinding.detection.plate.detect_plate(image, hsv_min, hsv_max, min_area)` is the reusable HSV detector from the earlier detection module.

They are intentionally not silently merged because their arguments and result contracts differ.

## Corrections made during migration

- Replaced working-directory-dependent imports with package-relative imports.
- Updated the ROS publisher to use the calibrated plate detector whose result format it expects (`found` and `corners`).
- Made ROS imports lazy in `CameraROS`, so importing `grinding` works outside a sourced ROS 2 environment.
- Updated the stale integration example: the uploaded source referenced `filter_kmeans_augmented`, which did not exist in the uploaded Python files. The new example uses the existing `detect_paint` implementation.
- Added a `pyproject.toml` and editable installation support.

## Validation performed

- All Python files passed bytecode compilation.
- The package imported successfully after editable installation.
- Calibration API smoke test ran against `plate_dataset/image_00022.jpg` and returned a uint8 mask and polygon results.
- ROS runtime behavior was not executed because ROS 2 dependencies and a live ROS graph are environment-specific.
