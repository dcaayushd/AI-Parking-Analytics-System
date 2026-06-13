from app.models import ModelProfile


def recommended_model_profiles() -> list[ModelProfile]:
    return [
        ModelProfile(
            id="vehicle-detector-edge-yolo11-obb",
            purpose="Low-latency edge vehicle and oriented-box detection",
            model_family="YOLO11 OBB or detector fine-tuned on site imagery",
            runtime="ONNX Runtime or TensorRT",
            target="Jetson, NVIDIA GPU edge node, or CPU fallback",
            notes=(
                "Use for high-frame-rate cameras where oriented parking angles matter. "
                "Export to ONNX/TensorRT and calibrate thresholds per site."
            ),
        ),
        ModelProfile(
            id="vehicle-detector-cloud-rtdetr",
            purpose="Higher-accuracy cloud or GPU batch detection",
            model_family="RT-DETR/RT-DETRv2-style real-time transformer detector",
            runtime="ONNX Runtime CUDA or TensorRT",
            target="Cloud GPU or central inference server",
            notes=(
                "Use when latency budget allows a heavier detector and model comparison shows "
                "better recall on occlusion, weather, and oblique viewpoints."
            ),
        ),
        ModelProfile(
            id="tracker-bytetrack",
            purpose="Multi-object tracking and temporal stabilization",
            model_family="ByteTrack-style detection association",
            runtime="Python service or compiled edge worker",
            target="Edge or API worker",
            notes=(
                "Associate high and low confidence boxes before slot fusion. This reduces flicker "
                "and improves arrival/departure event quality."
            ),
        ),
        ModelProfile(
            id="slot-texture-v1",
            purpose="Occupancy scoring for calibrated quadrilateral stalls",
            model_family="Random forest on rectified texture and contrast features",
            runtime="OpenCV RTrees",
            target="CPU",
            notes=(
                "Opt in with SLOT_CLASSIFIER_PATH after validation on the target cameras. "
                "Unsupported or off-frame geometry yields unknown."
            ),
        ),
        ModelProfile(
            id="slot-fusion-temporal-hysteresis",
            purpose="Slot occupancy decision layer",
            model_family="Calibrated polygon fusion plus temporal hysteresis",
            runtime="Backend service",
            target="API worker or edge worker",
            notes=(
                "Never publish binary occupancy from a single frame. Fuse detection, tracking, "
                "slot geometry, quality checks, and state-machine thresholds."
            ),
        ),
    ]
