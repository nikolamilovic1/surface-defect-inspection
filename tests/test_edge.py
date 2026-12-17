import numpy as np
import pytest
import torch

from sdi.data import INPUT_HEIGHT, INPUT_WIDTH, index_split
from sdi.edge import calibration_images, export_onnx, openvino_runner, ort_runner, predict_with, quantize_int8, time_runner
from sdi.model import build_model


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    model = build_model("unet", "resnet18", pretrained=False).eval()
    path = tmp_path_factory.mktemp("ckpt") / "model.pt"
    config = {"architecture": "unet", "encoder": "resnet18", "seed": 0}
    torch.save({"state_dict": model.state_dict(), "config": config, "epoch": 1, "val": {}}, path)
    return path, model


@pytest.fixture(scope="module")
def onnx_model(checkpoint, tmp_path_factory):
    path, _ = checkpoint
    return export_onnx(path, tmp_path_factory.mktemp("onnx") / "model.onnx")


def test_onnx_runtimes_match_pytorch(checkpoint, onnx_model):
    _, model = checkpoint
    x = np.random.default_rng(0).standard_normal((1, 3, INPUT_HEIGHT, INPUT_WIDTH)).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    for run in (ort_runner(onnx_model), openvino_runner(onnx_model, "CPU", "f32")):
        out = run(x)
        assert out.shape == (1, 1, INPUT_HEIGHT, INPUT_WIDTH)
        np.testing.assert_allclose(out, expected, atol=1e-3, rtol=1e-3)


def test_int8_quantization_runs_and_stays_close(onnx_model, tiny_dataset, tmp_path):
    images = calibration_images(tiny_dataset, n=4)
    assert len(images) == 4 and images[0].shape == (1, 3, INPUT_HEIGHT, INPUT_WIDTH)
    int8 = quantize_int8(onnx_model, images, tmp_path / "model_int8.xml")
    fp32, q = ort_runner(onnx_model), openvino_runner(int8, "CPU")
    a, b = fp32(images[0]), q(images[0])
    assert b.shape == a.shape and np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.9


def test_timing_and_prediction_helpers(onnx_model, tiny_dataset):
    run = ort_runner(onnx_model)
    timing = time_runner(run, warmup=1, repeats=3)
    assert timing.p50_ms > 0 and timing.images_per_s > 0
    [(prob, mask)] = predict_with(run, index_split(tiny_dataset / "test")[:1])
    assert prob.shape == mask.shape == (630, 230) and 0 <= prob.min() <= prob.max() <= 1
