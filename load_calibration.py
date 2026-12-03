import cv2

from src import (
    create_paint_mask,
    list_calibrations,
    load_calibration,
    extract_polygons,
    draw_polygons,
)


def process_image(plate, calibration):
    mask = create_paint_mask(
        plate,
        calibration,
    )

    polygons = extract_polygons(
        mask,
        min_area=1,
        epsilon_ratio=0.01,
    )

    result = draw_polygons(
        plate,
        polygons,
    )

    return mask, polygons, result


def main():
    print("Available calibrations:", list_calibrations())

    calibration_name = "example_calibration"
    calibration = load_calibration(calibration_name)

    print(f"Loaded calibration: {calibration_name}")

    image_path = "plate_dataset/image_00022.jpg"
    plate = cv2.imread(image_path)

    if plate is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    mask, polygons, result = process_image(
        plate,
        calibration,
    )

    cv2.imwrite("paint_mask.png", mask)
    cv2.imwrite("paint_polygons.png", result)

    print(f"Detected regions: {len(polygons)}")

    for region in polygons:
        print(
            f"Region {region['label']}: "
            f"area={region['area']:.1f}, "
            f"vertices={len(region['polygon'])}"
        )

    cv2.imshow("Paint mask", mask)
    cv2.imshow("Simplified polygons", result)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
