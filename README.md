# Measurement on ESP32-S3

## Criteria

- **Inference time:** Per window
- **Peak RAM usage:** Maximum observed internal heap delta during runtime
- **Flash / ROM usage:** Compiled firmware image size
- **PSRAM:** Not used by either model

## Model Comparison

| Model | Inference Time / Window | Peak RAM Usage | Flash / ROM Usage |
|------|-------------------------|---------------|-------------------|
| **1D CNN** | ~2.3ms | ~5.0 KB | 372.9 KB |
| **SVM** | ~86 µs | ~5.0 KB | 314.6 KB |

## Notes

- The 1D CNN latency is estimated
  assuming an **int8 quantized Conv1D model** running at **240 MHz** on ESP32-S3.
- Peak RAM usage is reported as the **maximum internal heap delta**, representing
  additional runtime memory pressure beyond static allocations.
- Both models execute entirely in **internal SRAM** with **no PSRAM usage**.
- Flash usage includes the model parameters, runtime libraries, and application
  code.

## Summary

The SVM model achieves ultra-low inference latency and a smaller flash footprint,
making it suitable for real-time and always-on sensing applications. The 1D CNN
incurs millisecond-level inference latency but remains well within the memory
constraints of the ESP32-S3, offering higher modeling capacity for temporal
feature learning.

