"""Public API for the Grinding Vision package."""

from .config import (
    CALIBRATION_DIR,
    DEFAULT_CALIBRATION,
    DEFAULT_CALIBRATION_NAME,
    DEFAULT_HSV_MIN,
    DEFAULT_HSV_MAX,
)
from .detection import (
    BaseCamera,
    CameraRunner,
    CameraSim,
    CameraROS,
    create_intensity_mask,
    create_contrast_mask,
    merge_regions,
    extract_paint_regions,
    polygons_mask,
    detect_paint,
    draw_plate,
    draw_plate_roi,
    draw_paint_regions,
    draw_paint_mask,
    create_debug_view,
)

from .calibration import (
    order_corners,
    create_plate_mask,
    find_plate_contour,
    contour_to_corners,
    detect_plate,
    crop_plate,
    extract_sample_lab,
    calculate_lab_gradient,
    extract_sample_edge_strength,
    create_paint_mask,
    draw_detection,
    extract_paint_polygons,
    extract_polygons,
    draw_polygons,
    get_calibration_path,
    list_calibrations,
    load_calibration,
    save_calibration,
)

from .vision import PaintDetection

__all__ = [
    "CALIBRATION_DIR",
    "DEFAULT_CALIBRATION",
    "DEFAULT_CALIBRATION_NAME",
    "DEFAULT_HSV_MIN",
    "DEFAULT_HSV_MAX",
    "BaseCamera",
    "CameraRunner",
    "CameraSim",
    "CameraROS",
    "create_intensity_mask",
    "create_contrast_mask",
    "merge_regions",
    "extract_paint_regions",
    "polygons_mask",
    "detect_paint",
    "draw_plate",
    "draw_plate_roi",
    "draw_paint_regions",
    "draw_paint_mask",
    "create_debug_view",
    "order_corners",
    "create_plate_mask",
    "find_plate_contour",
    "contour_to_corners",
    "detect_plate",
    "crop_plate",
    "extract_sample_lab",
    "calculate_lab_gradient",
    "extract_sample_edge_strength",
    "create_paint_mask",
    "draw_detection",
    "extract_paint_polygons",
    "extract_polygons",
    "draw_polygons",
    "get_calibration_path",
    "list_calibrations",
    "load_calibration",
    "save_calibration",
    "PaintCalibrationApp",
    "PaintDetection",
]


def __getattr__(name):
    if name == "PaintCalibrationApp":
        from .gui.calibration import PaintCalibrationApp

        return PaintCalibrationApp
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
