import numpy as np

from sdi.data import load_pair
from sdi.qualcomm import agreement, compute_units, latency, stratified_test_sample, to_results


def test_sample_is_stratified_and_repeatable(tiny_dataset):
    picked = stratified_test_sample(tiny_dataset, 4)
    assert [s.defective for s in picked] == [True, True, False, False]
    assert [s.id for s in picked] == [s.id for s in stratified_test_sample(tiny_dataset, 4)]


def test_device_outputs_in_either_layout_become_cropped_probabilities(tiny_dataset):
    samples = stratified_test_sample(tiny_dataset, 2)
    height, width = load_pair(samples[0])[1].shape
    nchw = np.full((1, 1, 672, 256), 10.0, dtype=np.float32)
    nhwc = np.full((1, 672, 256, 1), -10.0, dtype=np.float32)
    results = to_results([nchw, nhwc], samples)
    assert results[0][0].shape == (height, width) and results[0][0].min() > 0.99
    assert results[1][0].max() < 0.01


def test_agreement_and_compute_units():
    a = np.zeros((4, 4))
    a[:2] = 1.0
    b = np.zeros((4, 4))
    b[:1] = 1.0
    mask = np.zeros((4, 4), dtype=np.uint8)
    assert agreement([(a, mask)], [(a, mask)]) == 1.0
    assert agreement([(a, mask)], [(b, mask)]) == 2 * 4 / (8 + 4)
    assert agreement([(b * 0, mask)], [(b * 0, mask)]) == 1.0
    profile = {"execution_detail": [{"compute_unit": "NPU"}, {"compute_unit": "NPU"}, {"compute_unit": "CPU"}]}
    assert compute_units(profile) == {"NPU": 2, "CPU": 1}


def test_latency_is_the_median_of_the_timed_runs():
    summary = {"estimated_inference_time": 9000, "all_inference_times": [10000, 12000, 11000, 30000]}
    timing = latency({"execution_summary": summary})
    assert (timing["p50_ms"], timing["p95_ms"], timing["timed_runs"]) == (11.5, 27.3, 4)
    assert timing["ai_hub_estimate_ms"] == 9.0
    assert latency({"execution_summary": {"estimated_inference_time": 9000}})["p50_ms"] == 9.0
