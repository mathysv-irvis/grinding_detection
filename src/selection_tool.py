import json
import multiprocessing as mp
import os
import queue
import re
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .config import (
    CALIBRATION_DIR,
    DEFAULT_CALIBRATION,
    DEFAULT_CALIBRATION_NAME,
    DEFAULT_HSV_MAX,
    DEFAULT_HSV_MIN,
)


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


def put_latest(target_queue, item):
    try:
        target_queue.put_nowait(item)
        return
    except queue.Full:
        pass

    try:
        target_queue.get_nowait()
    except queue.Empty:
        pass

    try:
        target_queue.put_nowait(item)
    except queue.Full:
        pass


def camera_worker(
    camera_index,
    processing_queue,
    raw_queue,
    stop_event,
):
    capture = cv2.VideoCapture(camera_index)

    if not capture.isOpened():
        put_latest(
            raw_queue,
            ("error", f"Could not open camera {camera_index}."),
        )
        capture.release()
        return

    frame_id = 0

    try:
        while not stop_event.is_set():
            ret, frame = capture.read()

            if not ret:
                put_latest(
                    raw_queue,
                    ("error", "Could not read from the camera."),
                )
                break

            frame_id += 1

            put_latest(
                raw_queue,
                ("frame", frame_id, frame),
            )

            put_latest(
                processing_queue,
                (frame_id, frame),
            )

    finally:
        capture.release()


def processing_worker(
    processing_queue,
    result_queue,
    config_queue,
    stop_event,
):
    calibration = DEFAULT_CALIBRATION.copy()
    sample_point = None

    while not stop_event.is_set():
        # Retrieve the latest calibration settings.
        while True:
            try:
                config = config_queue.get_nowait()

                calibration = config["calibration"]
                sample_point = config["sample_point"]

            except queue.Empty:
                break

        try:
            frame_id, frame = processing_queue.get(
                timeout=0.05,
            )
        except queue.Empty:
            continue

        while True:
            try:
                frame_id, frame = processing_queue.get_nowait()
            except queue.Empty:
                break

        try:
            detection = detect_plate(frame)

            if not detection["found"]:
                display = frame.copy()

                cv2.putText(
                    display,
                    "PLATE NOT DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

                result = {
                    "frame_id": frame_id,
                    "found": False,
                    "plate": None,
                    "display": display,
                    "mask": None,
                    "corners": None,
                    "count": 0,
                }

            else:
                corners = detection["corners"]

                plate = crop_plate(
                    frame,
                    corners,
                    margin=int(calibration["plate_margin"]),
                )

                if calibration.get("sample_lab") is None:
                    mask = np.zeros(
                        plate.shape[:2],
                        dtype=np.uint8,
                    )

                    display = plate.copy()
                    count = 0

                    if sample_point is not None:
                        cv2.circle(
                            display,
                            tuple(sample_point),
                            6,
                            (0, 255, 0),
                            -1,
                            cv2.LINE_AA,
                        )

                else:
                    mask = create_paint_mask(
                        plate,
                        calibration,
                    )

                    display, count = draw_detection(
                        plate,
                        mask,
                        (tuple(sample_point) if sample_point is not None else None),
                    )

                result = {
                    "frame_id": frame_id,
                    "found": True,
                    "plate": plate,
                    "display": display,
                    "mask": mask,
                    "corners": corners,
                    "count": count,
                }

            put_latest(
                result_queue,
                result,
            )

        except Exception as exc:
            put_latest(
                result_queue,
                {
                    "frame_id": frame_id,
                    "found": False,
                    "plate": None,
                    "display": frame.copy(),
                    "mask": None,
                    "corners": None,
                    "count": 0,
                    "error": str(exc),
                },
            )


class PaintCalibrationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Paint Selection and Detection")
        self.root.geometry("1250x800")
        self.root.minsize(950, 650)

        self.calibration_name = DEFAULT_CALIBRATION_NAME
        self.calibration = load_calibration(self.calibration_name)

        self.capture = None
        self.source_type = None
        self.source_path = None

        self.current_frame = None
        self.current_plate = None
        self.current_display = None
        self.current_mask = None

        self.sample_point = None
        self.plate_corners = None

        self.playing = False
        self.after_id = None
        self.photo = None
        self.preview_scale = 1.0
        self.preview_offset = (0, 0)

        self.mp_context = mp.get_context("spawn")

        self.camera_process = None
        self.processing_process = None
        self.camera_stop_event = None

        self.camera_processing_queue = None
        self.camera_raw_queue = None
        self.camera_result_queue = None
        self.camera_config_queue = None

        self.camera_poll_id = None
        self.camera_has_processed = False

        self.build_ui()
        self.update_controls()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close,
        )

    def build_ui(self):
        toolbar = ttk.Frame(
            self.root,
            padding=8,
        )
        toolbar.pack(fill=tk.X)

        ttk.Button(
            toolbar,
            text="Open Image",
            command=self.open_image,
        ).pack(side=tk.LEFT, padx=3)

        ttk.Button(
            toolbar,
            text="Open Video",
            command=self.open_video,
        ).pack(side=tk.LEFT, padx=3)

        ttk.Button(
            toolbar,
            text="Open Camera",
            command=self.open_camera,
        ).pack(side=tk.LEFT, padx=3)

        ttk.Button(
            toolbar,
            text="Load Calibration",
            command=self.load_saved_calibration,
        ).pack(side=tk.LEFT, padx=(15, 3))

        ttk.Button(
            toolbar,
            text="Save Calibration",
            command=self.save_current_calibration,
        ).pack(side=tk.LEFT, padx=3)

        content = ttk.Frame(
            self.root,
            padding=(8, 0, 8, 8),
        )
        content.pack(
            fill=tk.BOTH,
            expand=True,
        )

        preview_frame = ttk.LabelFrame(
            content,
            text="Detected plate — click on the paint to remove",
            padding=5,
        )
        preview_frame.pack(
            side=tk.LEFT,
            fill=tk.BOTH,
            expand=True,
        )

        self.preview = tk.Canvas(
            preview_frame,
            background="#202020",
            highlightthickness=0,
        )
        self.preview.pack(
            fill=tk.BOTH,
            expand=True,
        )

        self.preview.bind(
            "<Button-1>",
            self.on_preview_click,
        )

        self.preview.bind(
            "<Configure>",
            self.on_preview_resize,
        )

        controls = ttk.LabelFrame(
            content,
            text="Paint calibration",
            padding=12,
            width=290,
        )
        controls.pack(
            side=tk.RIGHT,
            fill=tk.Y,
            padx=(8, 0),
        )
        controls.pack_propagate(False)

        self.status_variable = tk.StringVar(value="Open an image, video, or camera.")

        ttk.Label(
            controls,
            textvariable=self.status_variable,
            wraplength=250,
        ).pack(
            fill=tk.X,
            pady=(0, 12),
        )

        ttk.Separator(controls).pack(
            fill=tk.X,
            pady=5,
        )

        ttk.Label(
            controls,
            text="Color matching sensitivity",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(
            anchor="w",
            pady=(10, 0),
        )

        self.threshold_variable = tk.DoubleVar(
            value=float(self.calibration["color_threshold"])
        )

        self.threshold_value = ttk.Label(
            controls,
            text="",
        )
        self.threshold_value.pack(anchor="e")

        self.threshold_scale = tk.Scale(
            controls,
            variable=self.threshold_variable,
            from_=5,
            to=80,
            resolution=1,
            orient=tk.HORIZONTAL,
            showvalue=False,
            command=self.threshold_changed,
        )
        self.threshold_scale.pack(fill=tk.X)

        ttk.Label(
            controls,
            text="Higher values match more color variation.",
            wraplength=250,
        ).pack(anchor="w")

        ttk.Separator(controls).pack(
            fill=tk.X,
            pady=10,
        )

        ttk.Label(
            controls,
            text="Minimum edge contrast",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor="w")

        self.edge_variable = tk.DoubleVar(
            value=float(self.calibration.get("edge_threshold", 8.0))
        )

        self.edge_value = ttk.Label(
            controls,
            text="",
        )
        self.edge_value.pack(anchor="e")

        self.edge_scale = tk.Scale(
            controls,
            variable=self.edge_variable,
            from_=0,
            to=50,
            resolution=1,
            orient=tk.HORIZONTAL,
            showvalue=False,
            command=self.edge_changed,
        )
        self.edge_scale.pack(fill=tk.X)

        ttk.Label(
            controls,
            text="Rejects regions whose boundary changes gradually into the plate.",
            wraplength=250,
        ).pack(anchor="w")

        ttk.Separator(controls).pack(
            fill=tk.X,
            pady=10,
        )

        ttk.Label(
            controls,
            text="Minimum cluster area",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor="w")

        self.area_variable = tk.IntVar(value=int(self.calibration["min_area"]))

        self.area_value = ttk.Label(
            controls,
            text="",
        )
        self.area_value.pack(anchor="e")

        self.area_scale = tk.Scale(
            controls,
            variable=self.area_variable,
            from_=1,
            to=2000,
            resolution=1,
            orient=tk.HORIZONTAL,
            showvalue=False,
            command=self.area_changed,
        )
        self.area_scale.pack(fill=tk.X)

        ttk.Separator(controls).pack(
            fill=tk.X,
            pady=10,
        )

        ttk.Label(
            controls,
            text="Sample neighborhood radius",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(anchor="w")

        self.radius_variable = tk.IntVar(value=int(self.calibration["sample_radius"]))

        self.radius_value = ttk.Label(
            controls,
            text="",
        )
        self.radius_value.pack(anchor="e")

        self.radius_scale = tk.Scale(
            controls,
            variable=self.radius_variable,
            from_=1,
            to=20,
            resolution=1,
            orient=tk.HORIZONTAL,
            showvalue=False,
            command=self.radius_changed,
        )
        self.radius_scale.pack(fill=tk.X)

        ttk.Separator(controls).pack(
            fill=tk.X,
            pady=10,
        )

        self.calibrate_button = ttk.Button(
            controls,
            text="Select paint sample",
            command=self.enable_sample_selection,
        )
        self.calibrate_button.pack(
            fill=tk.X,
            pady=3,
        )

        self.clear_button = ttk.Button(
            controls,
            text="Clear paint selection",
            command=self.clear_sample,
        )
        self.clear_button.pack(
            fill=tk.X,
            pady=3,
        )

        self.play_button = ttk.Button(
            controls,
            text="Start video / camera",
            command=self.toggle_playback,
        )
        self.play_button.pack(
            fill=tk.X,
            pady=(15, 3),
        )

        self.save_mask_button = ttk.Button(
            controls,
            text="Export current mask",
            command=self.export_mask,
        )
        self.save_mask_button.pack(
            fill=tk.X,
            pady=3,
        )

        self.instruction_variable = tk.StringVar(
            value="Select a source, then click a paint sample on the detected plate."
        )

        ttk.Label(
            self.root,
            textvariable=self.instruction_variable,
            padding=(10, 5),
            anchor="w",
        ).pack(fill=tk.X)

    def update_controls(self):
        self.threshold_value.configure(text=f"{self.threshold_variable.get():.0f}")

        self.edge_value.configure(text=f"{self.edge_variable.get():.0f}")

        self.area_value.configure(text=str(self.area_variable.get()))

        self.radius_value.configure(text=str(self.radius_variable.get()))

    def open_image(self):
        path = filedialog.askopenfilename(
            title="Open plate image",
            filetypes=[
                (
                    "Images",
                    "*.jpg *.jpeg *.png *.bmp *.tif *.tiff",
                ),
                ("All files", "*.*"),
            ],
        )

        if not path:
            return

        self.stop_source()

        frame = cv2.imread(path)

        if frame is None:
            messagebox.showerror(
                "Image error",
                "Could not read this image.",
            )
            return

        self.source_type = "image"
        self.source_path = path
        self.current_frame = frame

        self.process_current_frame()

        self.instruction_variable.set(
            "Click directly on the paint area you want to remove."
        )

    def open_video(self):
        path = filedialog.askopenfilename(
            title="Open video",
            filetypes=[
                (
                    "Videos",
                    "*.mp4 *.avi *.mov *.mkv",
                ),
                ("All files", "*.*"),
            ],
        )

        if not path:
            return

        self.stop_source()

        capture = cv2.VideoCapture(path)

        if not capture.isOpened():
            capture.release()

            messagebox.showerror(
                "Video error",
                "Could not open this video.",
            )
            return

        ret, frame = capture.read()

        if not ret:
            capture.release()

            messagebox.showerror(
                "Video error",
                "Could not read video frames.",
            )
            return

        self.capture = capture
        self.source_type = "video"
        self.source_path = path
        self.current_frame = frame

        self.process_current_frame()

        self.instruction_variable.set(
            "Calibrate on this first frame, then start playback."
        )

    def open_camera(self):
        camera_index = simpledialog.askinteger(
            "Open camera",
            "Camera index:",
            initialvalue=0,
            minvalue=0,
            parent=self.root,
        )

        if camera_index is None:
            return

        self.stop_source()

        self.source_type = "camera"
        self.source_path = camera_index

        self.current_frame = None
        self.current_plate = None
        self.current_display = None
        self.current_mask = None
        self.plate_corners = None

        self.camera_has_processed = False

        self.camera_stop_event = self.mp_context.Event()

        self.camera_processing_queue = self.mp_context.Queue(maxsize=1)

        self.camera_raw_queue = self.mp_context.Queue(maxsize=1)

        self.camera_result_queue = self.mp_context.Queue(maxsize=1)

        self.camera_config_queue = self.mp_context.Queue(maxsize=1)

        self.send_camera_config()

        self.processing_process = self.mp_context.Process(
            target=processing_worker,
            args=(
                self.camera_processing_queue,
                self.camera_result_queue,
                self.camera_config_queue,
                self.camera_stop_event,
            ),
            daemon=True,
        )

        self.camera_process = self.mp_context.Process(
            target=camera_worker,
            args=(
                camera_index,
                self.camera_processing_queue,
                self.camera_raw_queue,
                self.camera_stop_event,
            ),
            daemon=True,
        )

        self.processing_process.start()
        self.camera_process.start()

        self.playing = True

        self.play_button.configure(
            text="Camera running",
            state=tk.DISABLED,
        )

        self.status_variable.set("Starting camera...")

        self.instruction_variable.set("live camera ON Select paint sample")

        self.poll_camera()

    def stop_source(self):
        self.playing = False

        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except tk.TclError:
                pass

            self.after_id = None

        if self.camera_poll_id is not None:
            try:
                self.root.after_cancel(self.camera_poll_id)
            except tk.TclError:
                pass

            self.camera_poll_id = None

        if self.camera_stop_event is not None:
            self.camera_stop_event.set()

        for process in (
            self.camera_process,
            self.processing_process,
        ):
            if process is not None:
                process.join(timeout=1.0)

                if process.is_alive():
                    process.terminate()
                    process.join(timeout=1.0)

        self.camera_process = None
        self.processing_process = None
        self.camera_stop_event = None

        # Release multiprocessing queues.
        for name in (
            "camera_processing_queue",
            "camera_raw_queue",
            "camera_result_queue",
            "camera_config_queue",
        ):
            target_queue = getattr(self, name, None)

            if target_queue is not None:
                try:
                    target_queue.cancel_join_thread()
                    target_queue.close()
                except (OSError, ValueError):
                    pass

                setattr(self, name, None)

        if self.capture is not None:
            self.capture.release()
            self.capture = None

        self.source_type = None
        self.source_path = None

        if hasattr(self, "play_button"):
            self.play_button.configure(
                text="Start video / camera",
                state=tk.NORMAL,
            )

    def send_camera_config(self):
        if self.camera_config_queue is None:
            return

        config = {
            "calibration": self.calibration.copy(),
            "sample_point": (
                tuple(self.sample_point) if self.sample_point is not None else None
            ),
        }

        put_latest(
            self.camera_config_queue,
            config,
        )

    def poll_camera(self):
        if self.source_type != "camera":
            return

        if not self.camera_has_processed and self.camera_raw_queue is not None:
            while True:
                try:
                    message = self.camera_raw_queue.get_nowait()
                except queue.Empty:
                    break

                if message[0] == "error":
                    self.status_variable.set(message[1])

                    self.play_button.configure(
                        text="Start video / camera",
                        state=tk.NORMAL,
                    )

                    self.playing = False
                    break

                if message[0] == "frame":
                    _, frame_id, frame = message

                    self.current_frame = frame
                    self.current_display = frame

                    self.render_preview()

        if self.camera_result_queue is not None:
            while True:
                try:
                    result = self.camera_result_queue.get_nowait()
                except queue.Empty:
                    break

                self.camera_has_processed = True

                self.current_frame = None
                self.current_plate = result["plate"]
                self.current_display = result["display"]
                self.current_mask = result["mask"]
                self.plate_corners = result["corners"]

                if "error" in result:
                    self.status_variable.set(f"Processing error: {result['error']}")

                elif not result["found"]:
                    self.status_variable.set(
                        "Plate not detected. Check the plate color and camera image."
                    )

                elif self.calibration.get("sample_lab") is None:
                    self.status_variable.set(
                        "Plate detected. Click on the paint to calibrate."
                    )

                else:
                    self.status_variable.set(
                        f"Paint clusters detected: {result['count']}"
                    )

                self.render_preview()

        if self.source_type == "camera":
            self.camera_poll_id = self.root.after(
                15,
                self.poll_camera,
            )

    def process_current_frame(self):
        if self.current_frame is None:
            return

        result = detect_plate(self.current_frame)

        if not result["found"]:
            self.current_plate = None
            self.plate_corners = None
            self.current_display = self.current_frame.copy()
            cv2.putText(
                self.current_display,
                "PLATE NOT DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            self.status_variable.set("Plate not detected")
            self.render_preview()
            return

        self.plate_corners = result["corners"]

        self.current_plate = crop_plate(
            self.current_frame,
            self.plate_corners,
            margin=int(self.calibration["plate_margin"]),
        )

        self.update_detection()

        self.status_variable.set(
            "Plate detected. "
            + (
                "Click on the paint to calibrate."
                if self.calibration["sample_lab"] is None
                else "Saved paint calibration is active."
            )
        )

    def update_detection(self):
        if self.source_type == "camera":
            self.send_camera_config()
            return

        if self.current_plate is None:
            return

        if self.calibration["sample_lab"] is None:
            self.current_display = self.current_plate.copy()

            if self.sample_point is not None:
                cv2.circle(
                    self.current_display,
                    self.sample_point,
                    6,
                    (0, 255, 0),
                    -1,
                )

            self.render_preview()
            return

        mask = create_paint_mask(
            self.current_plate,
            self.calibration,
        )

        self.current_display, count = draw_detection(
            self.current_plate,
            mask,
            self.sample_point,
        )

        self.current_mask = mask

        self.status_variable.set(f"Paint clusters detected: {count}")

        self.render_preview()

    def enable_sample_selection(self):
        if self.current_plate is None:
            messagebox.showinfo(
                "No plate",
                "Open an image, video or camera with a detectable plate first",
            )
            return

        self.instruction_variable.set(
            "Click on a representative point inside the paint to remove"
        )

    def on_preview_click(self, event):
        if self.current_plate is None or self.photo is None:
            return

        canvas_x = event.x
        canvas_y = event.y

        offset_x, offset_y = self.preview_offset

        image_x = (canvas_x - offset_x) / self.preview_scale

        image_y = (canvas_y - offset_y) / self.preview_scale

        height, width = self.current_plate.shape[:2]

        x = int(image_x)
        y = int(image_y)

        if x < 0 or y < 0 or x >= width or y >= height:
            return

        try:
            sample_lab = extract_sample_lab(
                self.current_plate,
                x,
                y,
                int(self.calibration["sample_radius"]),
            )

        except ValueError as exc:
            messagebox.showerror(
                "Sample error",
                str(exc),
            )
            return

        self.calibration["sample_lab"] = sample_lab

        self.calibration["sample_edge_strength"] = extract_sample_edge_strength(
            self.current_plate,
            x,
            y,
            int(self.calibration["sample_radius"]),
        )

        self.sample_point = (x, y)

        self.update_detection()

        self.instruction_variable.set(
            "Paint sample selected, adjust sensitivity and save the calibration"
        )

    def threshold_changed(self, value):
        self.calibration["color_threshold"] = float(value)
        self.update_controls()
        self.update_detection()

    def edge_changed(self, value):
        self.calibration["edge_threshold"] = float(value)
        self.update_controls()
        self.update_detection()

    def area_changed(self, value):
        self.calibration["min_area"] = int(float(value))
        self.update_controls()
        self.update_detection()

    def radius_changed(self, value):
        self.calibration["sample_radius"] = int(float(value))
        self.update_controls()

    def clear_sample(self):
        self.calibration["sample_lab"] = None
        self.calibration["sample_edge_strength"] = 0.0
        self.sample_point = None
        self.update_detection()
        self.instruction_variable.set(
            "Paint selection cleared, click on a new paint sample"
        )

    def save_current_calibration(self):
        if self.calibration["sample_lab"] is None:
            messagebox.showwarning(
                "No sample",
                "Click on a paint sample before saving calibration",
            )
            return

        name = simpledialog.askstring(
            "Save calibration",
            "Enter a name for this calibration:",
            initialvalue=self.calibration_name,
            parent=self.root,
        )

        if name is None:
            return

        try:
            path = save_calibration(
                self.calibration,
                name,
            )

        except ValueError as exc:
            messagebox.showerror(
                "Invalid name",
                str(exc),
            )
            return

        self.calibration_name = path.stem

        self.status_variable.set(f"Calibration saved: {path.name}")

        messagebox.showinfo(
            "Calibration saved",
            f"Calibration '{self.calibration_name}' saved to:\n{path}",
        )

    def load_saved_calibration(self):
        names = list_calibrations()

        if not names:
            messagebox.showinfo(
                "No calibrations",
                "No saved calibrations were found",
            )
            return

        name = simpledialog.askstring(
            "Load calibration",
            "Available calibrations:\n"
            + "\n".join(names)
            + "\n\nEnter the calibration name to load :",
            initialvalue=self.calibration_name,
            parent=self.root,
        )

        if name is None:
            return

        try:
            path = get_calibration_path(name)

        except ValueError as exc:
            messagebox.showerror(
                "Invalid name",
                str(exc),
            )
            return

        if not path.exists():
            messagebox.showerror(
                "Calibration not found",
                f"No calibration named '{name}' exists",
            )
            return

        self.calibration_name = path.stem

        self.calibration = load_calibration(self.calibration_name)

        self.sample_point = None

        self.threshold_variable.set(float(self.calibration["color_threshold"]))

        self.edge_variable.set(float(self.calibration.get("edge_threshold", 8.0)))

        self.area_variable.set(int(self.calibration["min_area"]))

        self.radius_variable.set(int(self.calibration["sample_radius"]))

        self.update_controls()
        self.update_detection()
        self.status_variable.set(f"Loaded calibration : {self.calibration_name}")

    def toggle_playback(self):
        if self.source_type == "camera":
            return

        if self.source_type != "video" or self.capture is None:
            messagebox.showinfo(
                "No video",
                "Open a video first",
            )
            return

        self.playing = not self.playing

        if self.playing:
            self.play_button.configure(text="Pause video")

            self.read_next_frame()

        else:
            self.play_button.configure(text="Start video")

            if self.after_id is not None:
                self.root.after_cancel(self.after_id)

                self.after_id = None

    def read_next_frame(self):
        if not self.playing or self.capture is None:
            return

        ret, frame = self.capture.read()

        if not ret:
            if self.source_type == "video":
                self.capture.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    0,
                )

                ret, frame = self.capture.read()

            if not ret:
                self.playing = False

                self.play_button.configure(text="Start video")

                return

        self.current_frame = frame

        self.process_current_frame()

        delay = 33

        if self.source_type == "video":
            fps = self.capture.get(cv2.CAP_PROP_FPS)

            if fps > 0:
                delay = max(
                    1,
                    int(1000 / fps),
                )

        self.after_id = self.root.after(
            delay,
            self.read_next_frame,
        )

    def export_mask(self):
        if self.current_plate is None:
            messagebox.showwarning(
                "No plate",
                "There is no detected plate",
            )
            return

        if self.calibration["sample_lab"] is None:
            messagebox.showwarning(
                "No calibration",
                "Select a paint sample before exporting a mask.",
            )
            return

        path = filedialog.asksaveasfilename(
            title="Export paint mask",
            defaultextension=".png",
            filetypes=[
                ("PNG image", "*.png"),
            ],
        )

        if not path:
            return

        mask = create_paint_mask(
            self.current_plate,
            self.calibration,
        )

        if not cv2.imwrite(path, mask):
            messagebox.showerror(
                "Export error",
                "Could not save the mask",
            )
            return

        messagebox.showinfo(
            "Mask exported",
            f"Mask saved to :\n{path}",
        )

    def on_preview_resize(self, event=None):
        self.render_preview()

    def render_preview(self):
        if self.current_display is None:
            return

        canvas_width = max(
            1,
            self.preview.winfo_width(),
        )

        canvas_height = max(
            1,
            self.preview.winfo_height(),
        )

        image_height, image_width = self.current_display.shape[:2]

        scale = min(
            canvas_width / image_width,
            canvas_height / image_height,
        )

        display_width = max(
            1,
            int(image_width * scale),
        )

        display_height = max(
            1,
            int(image_height * scale),
        )

        resized = cv2.resize(
            self.current_display,
            (display_width, display_height),
            interpolation=(cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR),
        )

        rgb = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2RGB,
        )

        image = Image.fromarray(rgb)

        self.photo = ImageTk.PhotoImage(image)

        offset_x = (canvas_width - display_width) // 2

        offset_y = (canvas_height - display_height) // 2

        self.preview_scale = scale
        self.preview_offset = (
            offset_x,
            offset_y,
        )

        self.preview.delete("all")

        self.preview.create_image(
            offset_x,
            offset_y,
            image=self.photo,
            anchor=tk.NW,
        )

    def close(self):
        self.stop_source()
        self.root.destroy()


def main():
    root = tk.Tk()

    app = PaintCalibrationApp(root)

    root.mainloop()


if __name__ == "__main__":
    mp.freeze_support()
    main()
