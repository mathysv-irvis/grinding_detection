import argparse
from pathlib import Path

import cv2

from grinding import (
    list_calibrations,
    load_calibration,
    PaintDetection,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", default="example_calibration")
    parser.add_argument("--image", default="plate_dataset/image_00022.jpg")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    print("Available calibrations:", list_calibrations())
    calibration = load_calibration(args.calibration)
    plate = cv2.imread(args.image)
    if plate is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    detector = PaintDetection(calibration)
    output = detector.process(plate)
    mask = output.mask
    polygons = output.polygons
    result = output.image

    output_dir = Path(args.output_dir)
    output_dir = "tmp" / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "paint_mask.png"), mask)
    cv2.imwrite(str(output_dir / "paint_polygons.png"), result)
    print(f"Detected regions: {len(polygons)}")
    for region in polygons:
        print(
            f"Region {region['label']}: area={region['area']:.1f}, vertices={len(region['polygon'])}"
        )


if __name__ == "__main__":
    main()
