from .wrapper import VisionWrapper
from ..calibration import create_paint_mask


class PaintDetection(VisionWrapper):
    def __init__(
        self,
        calibration,
        plate_crop=True,
        min_area=1,
        epsilon_ratio=0.01,
    ):
        super().__init__(
            plate_crop=plate_crop,
            min_area=min_area,
            epsilon_ratio=epsilon_ratio,
        )

        self.calibration = calibration

    def _process_mask(self, image):
        return create_paint_mask(
            image,
            self.calibration,
        )
