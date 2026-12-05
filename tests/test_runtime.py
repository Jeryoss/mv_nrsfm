import sys
from types import SimpleNamespace

import pytest
import torch

from nrsfm_pose.studio.runtime import create_detector, runtime_info


def test_cpu_runtime_remains_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"]),
    )
    assert runtime_info() == {
        "cuda": False,
        "devices": ["cpu"],
        "default_device": "cpu",
        "keypoint_devices": ["cpu"],
        "gpu_name": None,
    }


@pytest.mark.parametrize("detector_cuda", [False, True])
def test_gpu_is_preferred_and_2d_capability_is_reported_separately(
    monkeypatch, detector_cuda
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Test GPU")
    providers = ["CPUExecutionProvider"]
    if detector_cuda:
        providers.insert(0, "CUDAExecutionProvider")
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(get_available_providers=lambda: providers),
    )
    info = runtime_info()
    assert info["devices"] == ["cuda", "cpu"]
    assert info["default_device"] == "cuda"
    assert info["gpu_name"] == "Test GPU"
    assert ("cuda" in info["keypoint_devices"]) is detector_cuda


def detector_runtime(monkeypatch, providers, session_providers=None):
    calls, preloads, disabled = [], [], []
    session = SimpleNamespace(
        get_providers=lambda: session_providers or providers,
        disable_fallback=lambda: disabled.append(True),
    )
    detector = SimpleNamespace(
        det_model=SimpleNamespace(session=session),
        pose_model=SimpleNamespace(session=session),
    )

    def body(**options):
        calls.append(options)
        return detector

    monkeypatch.setitem(sys.modules, "rtmlib", SimpleNamespace(Body=body))
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            get_available_providers=lambda: providers,
            preload_dlls=lambda **options: preloads.append(options),
        ),
    )
    return detector, calls, preloads, disabled


def test_cpu_detection_does_not_request_gpu_libraries(monkeypatch):
    detector, calls, preloads, disabled = detector_runtime(
        monkeypatch, ["CPUExecutionProvider"]
    )
    assert create_detector("cpu") is detector
    assert calls == [
        {
            "mode": "balanced",
            "backend": "onnxruntime",
            "device": "cpu",
            "to_openpose": False,
        }
    ]
    assert preloads == disabled == []


def test_gpu_detection_verifies_both_sessions_and_disables_fallback(monkeypatch):
    detector, calls, preloads, disabled = detector_runtime(
        monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    assert create_detector("cuda") is detector
    assert calls[0]["device"] == "cuda"
    assert preloads == [{"cuda": True, "cudnn": True, "msvc": False}]
    assert len(disabled) == 2


def test_gpu_detection_requires_a_gpu_onnxruntime_installation(monkeypatch):
    _, calls, _, _ = detector_runtime(monkeypatch, ["CPUExecutionProvider"])
    with pytest.raises(ValueError, match="CUDA environment"):
        create_detector("cuda")
    assert calls == []


def test_gpu_detection_does_not_silently_accept_cpu_fallback(monkeypatch):
    detector_runtime(
        monkeypatch,
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        session_providers=["CPUExecutionProvider"],
    )
    with pytest.raises(ValueError, match="fallback was refused"):
        create_detector("cuda")
