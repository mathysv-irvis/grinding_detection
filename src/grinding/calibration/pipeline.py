"""Image-processing operations used by the paint calibration workflow."""

import cv2
import numpy as np

from ..config import DEFAULT_CALIBRATION, DEFAULT_HSV_MAX, DEFAULT_HSV_MIN

def order_corners(points):
    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("Expected four plate corners.")

    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points[:, 0] + points[:, 1]
    differences = points[:, 0] - points[:, 1]

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmax(differences)]
    ordered[3] = points[np.argmin(differences)]

    return ordered

def create_plate_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    return cv2.inRange(
        hsv,
        np.array(DEFAULT_HSV_MIN, dtype=np.uint8),
        np.array(DEFAULT_HSV_MAX, dtype=np.uint8),
    )

def find_plate_contour(mask, min_area=1000):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    valid = [contour for contour in contours if cv2.contourArea(contour) >= min_area]

    if not valid:
        return None

    return max(valid, key=cv2.contourArea)

def contour_to_corners(contour):
    perimeter = cv2.arcLength(contour, True)

    for epsilon_ratio in (0.01, 0.02, 0.03, 0.04, 0.05):
        polygon = cv2.approxPolyDP(
            contour,
            epsilon_ratio * perimeter,
            True,
        )

        if len(polygon) == 4:
            return order_corners(polygon.reshape(4, 2))

    rectangle = cv2.minAreaRect(contour)
    return order_corners(cv2.boxPoints(rectangle))

def detect_plate(image):
    mask = create_plate_mask(image)
    contour = find_plate_contour(mask)

    if contour is None:
        return {
            "found": False,
            "mask": mask,
            "corners": None,
            "contour": None,
        }

    return {
        "found": True,
        "mask": mask,
        "corners": contour_to_corners(contour),
        "contour": contour,
    }

def crop_plate(image, corners, margin=0):
    corners = order_corners(corners)

    top_left, top_right, bottom_right, bottom_left = corners

    width_top = np.linalg.norm(top_right - top_left)
    width_bottom = np.linalg.norm(bottom_right - bottom_left)
    height_left = np.linalg.norm(bottom_left - top_left)
    height_right = np.linalg.norm(bottom_right - top_right)

    width = max(int(max(width_top, width_bottom)), 1)
    height = max(int(max(height_left, height_right)), 1)

    destination = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(corners, destination)

    warped = cv2.warpPerspective(
        image,
        matrix,
        (width, height),
    )

    margin = max(0, int(margin))

    if margin == 0:
        return warped

    if warped.shape[0] <= 2 * margin or warped.shape[1] <= 2 * margin:
        return warped

    return warped[margin:-margin, margin:-margin]

def extract_sample_lab(plate, x, y, radius):
    height, width = plate.shape[:2]

    x1 = max(0, x - radius)
    x2 = min(width, x + radius + 1)
    y1 = max(0, y - radius)
    y2 = min(height, y + radius + 1)

    sample = plate[y1:y2, x1:x2]

    if sample.size == 0:
        raise ValueError("The selected sample is empty.")

    lab = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3).astype(np.float32)

    return np.median(pixels, axis=0).tolist()

def calculate_lab_gradient(lab):
    lab = lab.astype(np.float32)
    gradients = []

    for channel_index in range(3):
        channel = lab[:, :, channel_index]

        gradient_x = (
            cv2.Sobel(
                channel,
                cv2.CV_32F,
                1,
                0,
                ksize=3,
            )
            / 8.0
        )

        gradient_y = (
            cv2.Sobel(
                channel,
                cv2.CV_32F,
                0,
                1,
                ksize=3,
            )
            / 8.0
        )

        gradients.append(np.sqrt(gradient_x**2 + gradient_y**2))

    return np.sqrt(gradients[0] ** 2 + gradients[1] ** 2 + gradients[2] ** 2)

def extract_sample_edge_strength(plate, x, y, radius):
    height, width = plate.shape[:2]

    x1 = max(0, x - radius)
    x2 = min(width, x + radius + 1)
    y1 = max(0, y - radius)
    y2 = min(height, y + radius + 1)

    lab = cv2.cvtColor(plate, cv2.COLOR_BGR2LAB)
    gradient = calculate_lab_gradient(lab)
    sample_gradient = gradient[y1:y2, x1:x2]

    if sample_gradient.size == 0:
        return 0.0

    return float(np.percentile(sample_gradient, 70))

def create_paint_mask(plate, calibration):
    sample_lab = calibration.get("sample_lab")

    if sample_lab is None:
        return np.zeros(plate.shape[:2], dtype=np.uint8)

    lab = cv2.cvtColor(
        plate,
        cv2.COLOR_BGR2LAB,
    ).astype(np.float32)

    reference = np.asarray(
        sample_lab,
        dtype=np.float32,
    ).reshape(1, 1, 3)

    distance = np.sqrt(np.sum((lab - reference) ** 2, axis=2))

    color_threshold = float(calibration["color_threshold"])

    color_mask = np.where(
        distance <= color_threshold,
        255,
        0,
    ).astype(np.uint8)

    morphology_size = max(
        1,
        int(calibration["morphology_size"]),
    )

    if morphology_size % 2 == 0:
        morphology_size += 1

    if morphology_size > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (morphology_size, morphology_size),
        )

        color_mask = cv2.morphologyEx(
            color_mask,
            cv2.MORPH_OPEN,
            kernel,
        )

        color_mask = cv2.morphologyEx(
            color_mask,
            cv2.MORPH_CLOSE,
            kernel,
        )

    min_area = max(1, int(calibration["min_area"]))

    edge_threshold = float(calibration.get("edge_threshold", 8.0))

    sample_edge_strength = float(calibration.get("sample_edge_strength", 0.0))

    edge_threshold = max(
        edge_threshold,
        sample_edge_strength * 0.5,
    )

    gradient = calculate_lab_gradient(lab)

    edge_barrier = gradient >= edge_threshold

    segmentation_mask = color_mask.copy()
    segmentation_mask[edge_barrier] = 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        segmentation_mask,
        connectivity=8,
    )

    filtered = np.zeros_like(color_mask)

    boundary_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3),
    )

    for label_id in range(1, count):
        area = stats[label_id, cv2.CC_STAT_AREA]

        if area < min_area:
            continue

        component = (labels == label_id).astype(np.uint8) * 255

        eroded = cv2.erode(
            component,
            boundary_kernel,
            iterations=1,
        )

        boundary = (component > 0) & (eroded == 0)

        if not np.any(boundary):
            continue

        dilated = cv2.dilate(
            component,
            boundary_kernel,
            iterations=1,
        )

        edge_ring = (dilated > 0) & edge_barrier

        if np.any(edge_ring):
            boundary_values = gradient[edge_ring]
        else:
            boundary_values = gradient[boundary]

        boundary_strength = float(np.percentile(boundary_values, 60))

        if boundary_strength < edge_threshold:
            continue

        filtered[component > 0] = 255

    return filtered

def draw_detection(plate, mask, sample_point=None):
    output = plate.copy()

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    overlay = output.copy()

    cv2.fillPoly(
        overlay,
        contours,
        (0, 0, 255),
    )

    output = cv2.addWeighted(
        output,
        0.72,
        overlay,
        0.28,
        0,
    )

    cv2.drawContours(
        output,
        contours,
        -1,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )

    if sample_point is not None:
        cv2.circle(
            output,
            sample_point,
            6,
            (0, 255, 0),
            -1,
            cv2.LINE_AA,
        )

        cv2.circle(
            output,
            sample_point,
            10,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return output, len(contours)

def extract_paint_polygons(plate, calibration):
    mask = create_paint_mask(
        plate,
        calibration,
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    regions = []

    for label_id in range(1, num_labels):
        component_mask = (labels == label_id).astype(np.uint8) * 255

        contours, _ = cv2.findContours(
            component_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        for contour in contours:
            area = cv2.contourArea(contour)

            if area < 1:
                continue

            perimeter = cv2.arcLength(
                contour,
                True,
            )

            polygon = cv2.approxPolyDP(
                contour,
                0.01 * perimeter,
                True,
            )

            if len(polygon) < 3:
                continue

            regions.append(
                {
                    "label": label_id,
                    "area": area,
                    "polygon": polygon.reshape(-1, 2),
                }
            )

    return regions

def extract_polygons(mask, min_area=1, epsilon_ratio=0.01):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    polygons = []

    for label, contour in enumerate(contours, start=1):
        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        perimeter = cv2.arcLength(
            contour,
            True,
        )

        polygon = cv2.approxPolyDP(
            contour,
            epsilon_ratio * perimeter,
            True,
        )

        if len(polygon) < 3:
            continue

        polygons.append(
            {
                "label": label,
                "area": float(area),
                "polygon": polygon.reshape(-1, 2),
            }
        )

    return polygons

def draw_polygons(image, polygons):
    result = image.copy()

    for region in polygons:
        polygon = region["polygon"].astype(np.int32)

        cv2.polylines(
            result,
            [polygon],
            True,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        x, y = polygon[0]

        cv2.putText(
            result,
            str(region["label"]),
            (int(x), int(y) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    return result
