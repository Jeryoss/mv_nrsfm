"""Runtime capabilities and explicit device selection for 2D detection."""


def runtime_info():
    import torch
    import onnxruntime as ort

    cuda = torch.cuda.is_available()
    detector_cuda = cuda and "CUDAExecutionProvider" in ort.get_available_providers()
    return {
        "cuda": cuda,
        "devices": ["cuda", "cpu"] if cuda else ["cpu"],
        "default_device": "cuda" if cuda else "cpu",
        "keypoint_devices": ["cuda", "cpu"] if detector_cuda else ["cpu"],
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
    }


def create_detector(device):
    import onnxruntime as ort
    from rtmlib import Body

    if device == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise ValueError(
                "GPU 2D detection requires the CUDA environment with onnxruntime-gpu"
            )
        ort.preload_dlls(cuda=True, cudnn=True, msvc=False)
    detector = Body(
        mode="balanced", backend="onnxruntime", device=device, to_openpose=False
    )
    if device == "cuda":
        for model in (detector.det_model, detector.pose_model):
            if "CUDAExecutionProvider" not in model.session.get_providers():
                raise ValueError(
                    "2D detector could not initialize CUDA; CPU fallback was refused"
                )
            model.session.disable_fallback()
    return detector
