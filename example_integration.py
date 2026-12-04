"""Run the reusable paint detector on an image, video, or camera source."""

import argparse

import cv2

from grinding import CameraSim, detect_paint, draw_paint_regions


def process_frame(frame, intensity_min, intensity_max, merge_distance, mode, contrast_threshold):
    result = detect_paint(
        frame,
        intensity_min=intensity_min,
        intensity_max=intensity_max,
        merge_distance=merge_distance,
        detection_mode=mode,
        contrast_threshold=contrast_threshold,
    )
    display = draw_paint_regions(frame, result["regions"])
    return display, result["merged_mask"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="Image/video path or camera index (e.g. 0)")
    parser.add_argument("--intensity-min", type=int, default=20)
    parser.add_argument("--intensity-max", type=int, default=80)
    parser.add_argument("--merge-distance", type=int, default=0)
    parser.add_argument("--mode", choices=("intensity", "contrast"), default="intensity")
    parser.add_argument("--contrast-threshold", type=int, default=25)
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    camera = CameraSim(source)
    camera.start(
        process_frame,
        args.intensity_min,
        args.intensity_max,
        args.merge_distance,
        args.mode,
        args.contrast_threshold,
    )
    try:
        while camera.running:
            display = camera.get_display()
            if display is not None:
                cv2.imshow("Grinding paint detection", display)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
