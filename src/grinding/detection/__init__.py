from .camera import BaseCamera, CameraRunner, CameraSim, CameraROS
from .plate import detect_plate, crop_plate
from .paint import (
    create_intensity_mask,
    create_contrast_mask,
    merge_regions,
    extract_paint_regions,
    polygons_mask,
    detect_paint,
)
from .visualization import (
    draw_plate,
    draw_plate_roi,
    draw_paint_regions,
    draw_paint_mask,
    create_debug_view,
)

from .processing import process_image

__all__ = [
    "BaseCamera",
    "CameraRunner",
    "CameraSim",
    "CameraROS",
    "detect_plate",
    "crop_plate",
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
    "process_image",
]
