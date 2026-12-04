import cv2
import numpy as np

from ..calibration import (
    create_paint_mask,
    extract_polygons,
    draw_polygons,
    detect_plate,
)


def process_image(image, calibration, plate_roi=True):
    height, width = image.shape[:2]

    roi_mask = np.full((height, width), 255, dtype=np.uint8)

    if plate_roi:
        corners = detect_plate(image)

        if corners is None:
            empty_mask = np.zeros((height, width), dtype=np.uint8)
            return empty_mask, [], image.copy()

        corners_point = np.asarray(corners["corners"], dtype=np.int32).reshape(-1, 2)

        roi_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(roi_mask, [corners_point], 255)

        x, y, w, h = cv2.boundingRect(corners_point)

        roi_image = image[y : y + h, x : x + w]
        roi_polygon_mask = roi_mask[y : y + h, x : x + w]

    else:
        x, y = 0, 0
        roi_image = image
        roi_polygon_mask = roi_mask

    mask = create_paint_mask(roi_image, calibration)
    mask = cv2.bitwise_and(mask, roi_polygon_mask)
    polygons = extract_polygons(
        mask,
        min_area=1,
        epsilon_ratio=0.01,
    )

    for polygon in polygons:
        polygon["polygon"] = np.asarray(
            polygon["polygon"],
            dtype=np.int32,
        ) + np.array([x, y])

    full_mask = np.zeros((height, width), dtype=np.uint8)
    full_mask[y : y + mask.shape[0], x : x + mask.shape[1]] = mask

    result = draw_polygons(image.copy(), polygons)

    return full_mask, polygons, result
