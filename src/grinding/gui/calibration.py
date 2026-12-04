import multiprocessing as mp
import queue
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
from PIL import Image, ImageTk

from ..config import DEFAULT_CALIBRATION_NAME
from ..calibration.pipeline import (
    create_paint_mask,
    crop_plate,
    detect_plate,
    draw_detection,
    extract_sample_edge_strength,
    extract_sample_lab,
)
from ..calibration.storage import (
    get_calibration_path,
    list_calibrations,
    load_calibration,
    save_calibration,
)
from .workers import camera_worker, processing_worker, put_latest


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
    main()
