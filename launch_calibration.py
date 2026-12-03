import tkinter as tk

from src.config import CALIBRATION_DIR
from src.selection_tool import PaintCalibrationApp


def main():
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)

    root = tk.Tk()
    PaintCalibrationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
