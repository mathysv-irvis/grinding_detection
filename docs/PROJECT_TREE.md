# Reorganized project tree

```text
grinding/
├── pyproject.toml
├── README.md
├── config/
│   └── calibration_config.json
├── calibrations/
│   ├── default.json
│   └── example_calibration.json
├── docs/
│   ├── REFACTOR_NOTES.md
│   └── uml_class_diagram.mmd
├── plate_dataset/
├── scripts/
│   ├── launch_calibration.py
│   ├── load_calibration.py
│   └── ros_publisher.py
├── example_integration.py
└── src/
    └── grinding/
        ├── __init__.py
        ├── config.py
        ├── calibration/
        │   ├── __init__.py
        │   ├── pipeline.py
        │   ├── storage.py
        │   └── ros_settings.py
        ├── cli/
        │   ├── __init__.py
        │   └── load_calibration.py
        ├── detection/
        │   ├── __init__.py
        │   ├── camera.py
        │   ├── legacy.py
        │   ├── paint.py
        │   ├── plate.py
        │   ├── visualization.py
        │   └── filters/
        ├── gui/
        │   ├── __init__.py
        │   ├── calibration.py
        │   ├── legacy_calibration_ui.py
        │   └── workers.py
        └── ros/
            ├── __init__.py
            └── publisher.py
```
