import cv2
import numpy as np
import rclpy

from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import (
    UInt8MultiArray,
    MultiArrayDimension,
)

from cv_bridge import CvBridge

from ..calibration.pipeline import detect_plate, crop_plate
from ..detection.paint import detect_paint
from ..detection.visualization import draw_plate_roi
from ..calibration.ros_settings import load_values


class DetectionPublisher(Node):
    def __init__(self, camera_index=0):
        super().__init__("plate_contour_detection")

        self.bridge = CvBridge()

        self.publisher_plate_contour = self.create_publisher(
            Image,
            "/detection/plate_contour",
            10,
        )

        self.publisher_cam = self.create_publisher(
            Image,
            "/detection/cam",
            10,
        )

        self.publisher_mask = self.create_publisher(
            UInt8MultiArray,
            "/detection/mask",
            10,
        )

        self.publisher_mask_image = self.create_publisher(
            Image,
            "/detection/mask_image",
            10,
        )

        self.camera = cv2.VideoCapture(camera_index)

        if not self.camera.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index}.")

        self.frame = None
        self.display = None
        self.mask = None

        self.timer = self.create_timer(
            1.0 / 30.0,
            self.timer_callback,
        )

    def get_plate_transform(self, corners):
        corners = np.asarray(corners, dtype=np.float32)

        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            raise ValueError("Invalid plate corners.")

        contour = corners.reshape(-1, 1, 2)

        if abs(cv2.contourArea(contour)) < 10:
            raise ValueError("Plate corners form a degenerate quadrilateral.")

        top_left, top_right, bottom_right, bottom_left = corners

        width_top = np.linalg.norm(top_right - top_left)
        width_bottom = np.linalg.norm(bottom_right - bottom_left)
        height_left = np.linalg.norm(bottom_left - top_left)
        height_right = np.linalg.norm(bottom_right - top_right)

        width = max(int(max(width_top, width_bottom)), 1)
        height = max(int(max(height_left, height_right)), 1)

        if width < 2 or height < 2:
            raise ValueError("Detected plate is too small.")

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

        if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
            raise ValueError("Singular perspective transformation.")

        inverse_matrix = np.linalg.inv(matrix)

        return matrix, inverse_matrix, width, height

    def map_regions_to_camera(
        self,
        regions,
        corners,
        margin,
    ):
        (
            _,
            inverse_matrix,
            _,
            _,
        ) = self.get_plate_transform(corners)

        margin = max(
            0,
            int(margin),
        )

        mapped_regions = []

        for region in regions:
            polygon = np.asarray(
                region["polygon"],
                dtype=np.float32,
            )

            if len(polygon) < 3:
                continue

            polygon_warped = polygon.copy()

            polygon_warped[:, 0] += margin
            polygon_warped[:, 1] += margin

            polygon_warped = polygon_warped.reshape(
                -1,
                1,
                2,
            )

            polygon_camera = cv2.perspectiveTransform(
                polygon_warped,
                inverse_matrix,
            )

            polygon_camera = polygon_camera.reshape(
                -1,
                2,
            )

            mapped_region = region.copy()

            mapped_region["polygon"] = polygon_camera

            mapped_regions.append(mapped_region)

        return mapped_regions

    def create_camera_mask(
        self,
        regions,
        image_shape,
    ):
        height, width = image_shape[:2]

        mask = np.zeros(
            (
                height,
                width,
            ),
            dtype=np.uint8,
        )

        for region in regions:
            polygon = np.asarray(
                region["polygon"],
                dtype=np.float32,
            )

            if len(polygon) < 3:
                continue

            polygon = np.round(polygon).astype(np.int32)

            polygon[:, 0] = np.clip(
                polygon[:, 0],
                0,
                width - 1,
            )

            polygon[:, 1] = np.clip(
                polygon[:, 1],
                0,
                height - 1,
            )

            cv2.fillPoly(
                mask,
                [polygon],
                255,
            )

        return mask

    def draw_paint_regions(
        self,
        image,
        regions,
    ):
        output = image.copy()

        for index, region in enumerate(regions):
            polygon = np.asarray(
                region["polygon"],
                dtype=np.float32,
            )

            if len(polygon) < 3:
                continue

            polygon = np.round(polygon).astype(np.int32)

            cv2.polylines(
                output,
                [polygon],
                isClosed=True,
                color=(0, 0, 255),
                thickness=2,
                lineType=cv2.LINE_AA,
            )

            moments = cv2.moments(polygon)

            if moments["m00"] == 0:
                continue

            center_x = int(moments["m10"] / moments["m00"])

            center_y = int(moments["m01"] / moments["m00"])

            area = region.get(
                "area",
                0,
            )

            cv2.putText(
                output,
                f"{index + 1}: {area:.0f}",
                (
                    center_x,
                    center_y,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        return output

    def process_frame(
        self,
        image,
    ):
        params = load_values()

        plate_result = detect_plate(image)

        if not plate_result["found"]:
            output = image.copy()

            cv2.putText(
                output,
                "PLATE NOT DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

            empty_mask = np.zeros(
                image.shape[:2],
                dtype=np.uint8,
            )

            return (
                output,
                empty_mask,
            )

        corners = plate_result["corners"]

        try:
            self.get_plate_transform(corners)
        except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
            self.get_logger().warning(f"Invalid plate detection: {exc}")

            output = image.copy()

            cv2.putText(
                output,
                "INVALID PLATE DETECTION",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

            empty_mask = np.zeros(image.shape[:2], dtype=np.uint8)

            return output, empty_mask

        margin = int(params["plate_margin"])

        plate_roi = crop_plate(
            image,
            corners,
            margin=margin,
        )

        paint_result = detect_paint(
            plate_roi,
            intensity_min=params["intensity_min"],
            intensity_max=params["intensity_max"],
            merge_distance=params["merge_distance"],
            detection_mode=params.get(
                "detection_mode",
                "intensity",
            ),
            contrast_threshold=params.get(
                "contrast_threshold",
                25,
            ),
        )

        camera_regions = self.map_regions_to_camera(
            paint_result["regions"],
            corners,
            margin,
        )

        camera_mask = self.create_camera_mask(
            camera_regions,
            image.shape,
        )

        output = draw_plate_roi(
            image,
            plate_result,
            margin,
        )

        output = self.draw_paint_regions(
            output,
            camera_regions,
        )

        return (
            output,
            camera_mask,
        )

    def publish_cam(self, stamp):
        if self.frame is None:
            return

        msg = self.bridge.cv2_to_imgmsg(
            self.frame,
            encoding="bgr8",
        )

        msg.header.stamp = stamp
        self.publisher_cam.publish(msg)

    def publish_plate_contour(self, stamp):
        if self.display is None:
            return

        msg = self.bridge.cv2_to_imgmsg(
            self.display,
            encoding="bgr8",
        )

        msg.header.stamp = stamp
        self.publisher_plate_contour.publish(msg)

    def publish_mask_image(self, stamp):
        if self.mask is None:
            return

        binary = (self.mask > 0).astype(np.uint8) * 255

        msg = self.bridge.cv2_to_imgmsg(
            binary,
            encoding="mono8",
        )

        msg.header.stamp = stamp
        self.publisher_mask_image.publish(msg)

    def publish_mask(self, stamp):
        if self.mask is None:
            return

        binary = (self.mask > 0).astype(np.uint8)

        height, width = binary.shape

        msg = UInt8MultiArray()

        msg.layout.dim = [
            MultiArrayDimension(
                label="height",
                size=height,
                stride=height * width,
            ),
            MultiArrayDimension(
                label="width",
                size=width,
                stride=width,
            ),
        ]

        msg.data = binary.flatten().tolist()

        self.publisher_mask.publish(msg)

    def camera_callback(self):
        ret, frame = self.camera.read()

        if not ret:
            self.get_logger().warning("Failed to capture camera frame.")
            return

        display, mask = self.process_frame(frame)

        self.frame = frame
        self.display = display
        self.mask = mask

    def timer_callback(self):
        self.camera_callback()

        if self.frame is None:
            return

        stamp = self.get_clock().now().to_msg()

        self.publish_plate_contour(stamp)
        self.publish_cam(stamp)
        self.publish_mask(stamp)
        self.publish_mask_image(stamp)

    def destroy_node(self):
        if self.camera is not None:
            self.camera.release()

        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    node = None

    try:
        node = DetectionPublisher(camera_index=6)
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
