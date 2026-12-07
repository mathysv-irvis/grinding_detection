from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from ..calibration import detect_plate, extract_polygons, draw_polygons


@dataclass
class VisionResult:
    image: np.ndarray
    mask: np.ndarray
    polygons: list = field(default_factory=list)
    data: dict = field(default_factory=dict)


class VisionWrapper:
    def __init__(
        self,
        mask_processor: Optional[Callable] = None,
        plate_crop: bool = True,
        min_area: float = 1,
        epsilon_ratio: float = 0.01,
    ):
        self.mask_processor = mask_processor
        self.plate_crop = plate_crop
        self.min_area = min_area
        self.epsilon_ratio = epsilon_ratio

    def process(self, image, *args, **kwargs) -> VisionResult:
        image = self._format_input(image)

        roi_image, roi_mask, offset, detected = self._roi_plate(image)

        if not detected:
            return self._empty_result(image)

        processor = self.mask_processor or self._process_mask

        mask = processor(roi_image, *args, **kwargs)
        mask = self._format_mask(mask, roi_image.shape[:2])

        mask = cv2.bitwise_and(mask, roi_mask)

        full_mask = self._restore_mask(
            mask,
            image.shape[:2],
            offset,
        )

        polygons = extract_polygons(
            full_mask,
            min_area=self.min_area,
            epsilon_ratio=self.epsilon_ratio,
        )

        result_image = draw_polygons(
            image.copy(),
            polygons,
        )

        return VisionResult(
            mask=full_mask,
            polygons=polygons,
            image=result_image,
            data={
                "plate_detected": True,
                "roi": (
                    offset[0],
                    offset[1],
                    roi_image.shape[1],
                    roi_image.shape[0],
                ),
            },
        )

    def _process_mask(self, image, *args, **kwargs):
        raise NotImplementedError(
            "Subclasses must implement _process_mask() or provide a mask_processor."
        )

    def _roi_plate(self, image):
        height, width = image.shape[:2]

        if not self.plate_crop:
            roi_mask = np.full(
                (height, width),
                255,
                dtype=np.uint8,
            )

            return image, roi_mask, (0, 0), True

        corners = detect_plate(image)

        if corners is None:
            return None, None, (0, 0), False

        corners = np.asarray(
            corners["corners"],
            dtype=np.int32,
        ).reshape(-1, 2)

        roi_mask = np.zeros(
            (height, width),
            dtype=np.uint8,
        )

        cv2.fillPoly(
            roi_mask,
            [corners],
            255,
        )

        x, y, w, h = cv2.boundingRect(corners)

        return (
            image[y : y + h, x : x + w],
            roi_mask[y : y + h, x : x + w],
            (x, y),
            True,
        )

    @staticmethod
    def _format_input(image):
        if image is None:
            raise ValueError("Input image cannot be None.")

        image = np.asarray(image)

        if image.ndim == 2:
            image = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2BGR,
            )

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Input image must have shape (H, W, 3) or (H, W).")

        if image.dtype != np.uint8:
            raise TypeError("Input image must use uint8 format.")

        return np.ascontiguousarray(image)

    @staticmethod
    def _format_mask(mask, expected_shape):
        if mask is None:
            raise ValueError("Mask processor returned None.")

        mask = np.asarray(mask)

        if mask.ndim == 3:
            if mask.shape[2] == 3:
                mask = cv2.cvtColor(
                    mask,
                    cv2.COLOR_BGR2GRAY,
                )
            else:
                raise ValueError("Mask must be a 2D array.")

        if mask.ndim != 2:
            raise ValueError("Mask must be a 2D array.")

        if mask.shape != expected_shape:
            raise ValueError("Mask dimensions must match the processor input image.")

        return np.where(
            mask > 0,
            255,
            0,
        ).astype(np.uint8)

    @staticmethod
    def _restore_mask(mask, original_shape, offset):
        height, width = original_shape
        x, y = offset

        full_mask = np.zeros(
            (height, width),
            dtype=np.uint8,
        )

        roi_height, roi_width = mask.shape

        full_mask[
            y : y + roi_height,
            x : x + roi_width,
        ] = mask

        return full_mask

    @staticmethod
    def _empty_result(image):
        height, width = image.shape[:2]

        return VisionResult(
            image=image.copy(),
            mask=np.zeros((height, width), dtype=np.uint8),
            polygons=[],
            data={"plate_detected": False},
        )
