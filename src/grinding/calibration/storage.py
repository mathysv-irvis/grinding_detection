import json
import os
import re
import numpy as np

from ..config import CALIBRATION_DIR, DEFAULT_CALIBRATION, DEFAULT_CALIBRATION_NAME


def get_calibration_path(name=DEFAULT_CALIBRATION_NAME):
    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        str(name).strip(),
    ).strip("_")

    if not safe_name:
        raise ValueError("Calibration name cannot be empty.")

    CALIBRATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    return CALIBRATION_DIR / f"{safe_name}.json"


def list_calibrations():
    CALIBRATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    return sorted(path.stem for path in CALIBRATION_DIR.glob("*.json"))


def load_calibration(name=DEFAULT_CALIBRATION_NAME):
    path = get_calibration_path(name)

    if not path.exists():
        return DEFAULT_CALIBRATION.copy()

    try:
        with open(path, "r", encoding="utf-8") as file:
            values = json.load(file)

        result = DEFAULT_CALIBRATION.copy()

        if isinstance(values, dict):
            for key in result:
                if key in values:
                    result[key] = values[key]

        if result["sample_lab"] is not None:
            sample = np.asarray(
                result["sample_lab"],
                dtype=np.float32,
            )

            if sample.shape != (3,) or not np.isfinite(sample).all():
                result["sample_lab"] = None

        return result

    except (
        OSError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
    ):
        return DEFAULT_CALIBRATION.copy()


def save_calibration(calibration, name=DEFAULT_CALIBRATION_NAME):
    path = get_calibration_path(name)
    temporary_path = path.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(calibration, file, indent=4)

    os.replace(temporary_path, path)

    return path
