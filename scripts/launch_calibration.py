"""Launch the interactive paint calibration application."""

import tkinter as tk

from grinding.config import CALIBRATION_DIR
from grinding.gui.calibration import PaintCalibrationApp


def main():
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    PaintCalibrationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
