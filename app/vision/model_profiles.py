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
            id="slot-cnn-v4",
            purpose="Check whether a vehicle is in the target stall or crossing its edge",
            model_family="Two-view CNN with a corner occlusion check",
            runtime="OpenCV DNN",
            target="CPU",
            notes=(
                "Check borderline occupied calls for dependence on a single corner. "
                "Unstable calls become unknown. Validate each camera before enabling."
            ),
        ),
        ModelProfile(
            id="slot-cnn-v3",
            purpose="Distinguish parked vehicles from neighboring vehicles at stall boundaries",
            model_family="Two convolutional networks with selective wider context",
            runtime="OpenCV DNN",
            target="CPU",
            notes=(
                "Validate on the target camera before setting SLOT_CLASSIFIER_PATH. "
                "Conflicting views or invalid geometry yield unknown. Video arrivals "
                "require consecutive occupied samples."
            ),
        ),
        ModelProfile(
            id="slot-cnn-v2",
            purpose="High-precision occupancy scoring for calibrated quadrilateral stalls",
            model_family="Convolutional network with selective mirrored views",
            runtime="OpenCV DNN",
            target="CPU",
            notes=(
                "Validate on the target camera before setting SLOT_CLASSIFIER_PATH. "
                "Blank or ambiguous stalls return unknown. Video arrivals require "
                "consecutive occupied samples."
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
