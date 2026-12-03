from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_DIR = PROJECT_ROOT / "calibrations"
DEFAULT_CALIBRATION_NAME = "default"

DEFAULT_HSV_MIN = (0, 40, 40)
DEFAULT_HSV_MAX = (30, 255, 255)

DEFAULT_CALIBRATION = {
    "sample_lab": None,
    "color_threshold": 22.0,
    "edge_threshold": 8.0,
    "sample_edge_strength": 0.0,
    "sample_radius": 5,
    "min_area": 30,
    "morphology_size": 3,
    "plate_margin": 0,
}
