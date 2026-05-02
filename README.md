# Vehicle Speed Estimation: AI Surveillance Module

This module is a high-performance AI surveillance component designed to estimate real-time vehicle velocity from a single camera feed using computer vision and geometric transformation techniques.

---

## 🚀 How It Works

Traditional pixel-tracking cannot measure speed accurately because objects appear to move faster when they are closer to the camera lens.

This module solves that problem using a Perspective View Transformer.

### 1. Coordinate Transformation

The estimator maps 2D image coordinates (pixels) into a 2D ground plane (meters).

It uses the `BOTTOM_CENTER` anchor of a vehicle’s bounding box to represent its physical position on the road.

### 2. Velocity Calculation

By tracking the displacement of transformed points over a sliding window, the system calculates speed.

- **Distance:** Measured as the Euclidean distance between the start and end points in transformed meter-space.
- **Time Delta:** Calculated using video FPS and the number of frames stored in the history buffer.
- **Conversion:** Velocity is converted from `m/s` to `km/h` using the standard `3.6` multiplier.

---

## 🛠 Technical Implementation

### Key Features

- **Temporal Stability:** Uses a `deque` buffer to reduce tracking jitters and produce smoother speed readings.
- **Dynamic History:** Configurable `max_history_seconds` balances responsiveness and estimation accuracy.
- **Memory Management:** Automatically removes old tracking data for long-running surveillance performance.

---

## 📦 Class Structure

| Method | Purpose |
|---|---|
| `__init__` | Initializes FPS, perspective mapping, and coordinate history buffer |
| `calculate_speed` | Performs Euclidean distance calculation and unit conversion (`km/h`) |
| `update` | Transforms anchors, updates history, and attaches speed data to detections |

---

## 📊 Integration

This module supports:

- Real-time traffic monitoring
- Automated surveillance workflows
- AI-powered transportation analytics

### Accuracy

Highly dependent on proper calibration of the `ViewTransformer` using real-world road measurements.

### Dependencies

- `numpy`
- `supervision`

### Metadata Output

Injects a `"speed"` key into:

```python
detections.data
```

for use in UI overlays, analytics dashboards, or database logging.

---
