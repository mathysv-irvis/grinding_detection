import queue
import cv2
import numpy as np

from ..config import DEFAULT_CALIBRATION
from ..calibration.pipeline import (
    detect_plate,
    crop_plate,
    create_paint_mask,
    draw_detection,
)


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
