"""Deterministic algorithm tests; synthetic fixtures are not accuracy benchmarks."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.camera_detectors import (
    DETECTORS, analyze_camera_quality, detect_noise, detect_color_uniformity,
    detect_vignetting, detect_stripes,
)
from src.cv_detectors import analyze_cv_quality

ROOT = Path(__file__).resolve().parents[1]


def gray(size=256, value=128):
    return np.full((size, size, 3), value, dtype=np.uint8)


def encode(values):
    a = np.clip(np.round(values), 0, 255).astype(np.uint8)
    return np.repeat(a[..., None], 3, axis=2) if a.ndim == 2 else a


@pytest.mark.parametrize("name", DETECTORS)
def test_flat_field_negative_and_unconfirmed_scene(name):
    result = DETECTORS[name](gray(), uniform_field=True)
    assert result.verdict == "not_detected"
    assert result.is_anomaly is False
    unknown = DETECTORS[name](gray())
    assert unknown.verdict == "inconclusive" and unknown.is_anomaly is None
    json.dumps(unknown.to_dict(), allow_nan=False)


def test_noise_estimates_known_sigma_and_respects_threshold():
    rng = np.random.default_rng(52)
    image = encode(128 + rng.normal(0, 10, (256, 256, 3)))
    measured = detect_noise(image, uniform_field=True)
    assert measured.is_anomaly is True
    assert measured.metrics["median_sigma_rgb"] == pytest.approx([10, 10, 10], abs=1)
    assert detect_noise(image, uniform_field=True, sigma_threshold=20).is_anomaly is False
    # Smooth intensity gradients are eliminated by the diagonal high-pass filter.
    ramp = encode(np.broadcast_to(np.linspace(64, 192, 256), (256, 256)))
    assert detect_noise(ramp, uniform_field=True).is_anomaly is False


def test_local_noise_roi_maps_back_to_source_pixels():
    rng = np.random.default_rng(9)
    image = gray(384)
    image[128:256, 128:256] = encode(128 + rng.normal(0, 12, (128, 128, 3)))
    found = detect_noise(image, roi=[128, 128, 256, 256], uniform_field=True)
    assert found.is_anomaly
    assert all(128 <= r["bbox"][0] < r["bbox"][2] <= 256 for r in found.regions)
    assert all(128 <= r["bbox"][1] < r["bbox"][3] <= 256 for r in found.regions)
    assert not detect_noise(image, roi=[0, 0, 128, 128], uniform_field=True).is_anomaly


def test_purple_patch_and_other_color_nonuniformity_are_separate():
    image = gray()
    image[64:128, 64:128] = [160, 100, 170]
    result = detect_color_uniformity(image, uniform_field=True)
    assert result.is_anomaly and result.metrics["purple_area_ratio"] == pytest.approx(1/16)
    assert any(r["kind"] == "purple_patch" and r["bbox"] == [64, 64, 96, 96] for r in result.regions)
    image[64:128, 64:128] = [100, 160, 100]
    green = detect_color_uniformity(image, uniform_field=True)
    assert green.is_anomaly and green.metrics["purple_area_ratio"] == 0
    assert all(r["kind"] == "color_nonuniformity" for r in green.regions)
    assert not detect_color_uniformity(image, uniform_field=True,
                                      delta_ab_threshold=200).is_anomaly


def test_color_metric_ignores_neutral_brightness_gradient():
    ramp = encode(np.broadcast_to(np.linspace(64, 192, 256), (256, 256)))
    assert not detect_color_uniformity(ramp, uniform_field=True).is_anomaly
    # Whole-frame tint requires an external reference, which this detector does not invent.
    assert not detect_color_uniformity(np.full((256, 256, 3), [160, 100, 170], np.uint8),
                                      uniform_field=True).is_anomaly


def test_radial_darkening_and_asymmetric_lighting():
    y, x = np.mgrid[-1:1:256j, -1:1:256j]
    image = encode(180 * (1 - .35*(x*x+y*y)))
    result = detect_vignetting(image, uniform_field=True)
    assert result.is_anomaly and len(result.regions) == 4
    assert result.metrics["median_falloff_ratio"] > .30
    assert not detect_vignetting(image, uniform_field=True, falloff_threshold=.8).is_anomaly
    directional = encode(np.broadcast_to(np.linspace(60, 180, 256), (256, 256)))
    rejected = detect_vignetting(directional, uniform_field=True)
    assert rejected.verdict == "inconclusive" and rejected.is_anomaly is None


@pytest.mark.parametrize("direction", ["horizontal", "vertical"])
def test_stripes_detect_direction_and_period(direction):
    pattern = 128 + 20*np.sin(2*np.pi*np.arange(256)/16)
    image = np.broadcast_to(pattern[:, None] if direction == "horizontal" else pattern, (256, 256))
    result = detect_stripes(encode(image), uniform_field=True)
    assert result.is_anomaly
    assert result.metrics[direction]["periodic_candidate"]
    assert result.metrics[direction]["dominant_period_pixels"] == pytest.approx(16)
    other = "vertical" if direction == "horizontal" else "horizontal"
    assert result.metrics[other]["band_count"] == 0
    assert all(r["kind"] == direction+"_band" for r in result.regions)
    assert not detect_stripes(encode(image), uniform_field=True, amplitude_threshold=1).is_anomaly


def test_stripes_single_band_and_smooth_field_negative():
    image = gray()
    image[100:108] = 100
    result = detect_stripes(image, uniform_field=True)
    assert result.is_anomaly
    assert any(r["bbox"][1] <= 100 and r["bbox"][3] >= 108 for r in result.regions)
    y, x = np.mgrid[-1:1:256j, -1:1:256j]
    smooth = encode(128 + 15*x + 10*y*y)
    assert not detect_stripes(smooth, uniform_field=True).is_anomaly


@pytest.mark.parametrize("name", DETECTORS)
@pytest.mark.parametrize("value", [0, 255, 8])
def test_unusable_exposure_never_claims_normal(name, value):
    result = DETECTORS[name](gray(value=value), uniform_field=True)
    assert result.verdict == "inconclusive" and result.is_anomaly is None


@pytest.mark.parametrize("image,roi", [
    (gray().astype(float), None), (gray()[..., 0], None), (gray(32), None),
    (gray(), [-1, 0, 100, 100]), (gray(), [0, 0, 999, 999]),
    (gray(), [0, 0, 20, 20]), (gray(), [0., 0, 100, 100]),
])
def test_bad_inputs_fail_explicitly(image, roi):
    with pytest.raises(ValueError):
        detect_noise(image, roi=roi)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -1, 0, True])
def test_bad_threshold_rejected(threshold):
    with pytest.raises(ValueError):
        detect_noise(gray(), sigma_threshold=threshold)


def test_config_validation_and_selected_detectors():
    for config in [{"typo": 1}, {"detectors": {"typo": {}}},
                   {"uniform_field": "false"}, {"detectors": {"noise": {"enabled": "false"}}}]:
        with pytest.raises(ValueError):
            analyze_camera_quality(gray(), config)
    with pytest.raises(TypeError):
        analyze_camera_quality(gray(), {"detectors": {"noise": {"typo": 7}}})
    result = analyze_camera_quality(gray(), {"uniform_field": True, "detectors": {
        "noise": {}, "stripes": {"enabled": False}}})
    assert set(result["results"]) == {"noise"}
    assert result["policy"] == "diagnostic_only"


def test_existing_cv_path_opt_in_without_changing_ui_score():
    image = Image.fromarray(gray())
    old = analyze_cv_quality(image)
    new = analyze_cv_quality(image, {"camera": {"enabled": True, "uniform_field": True}})
    assert old.camera_analysis is None
    assert old.overall_quality_score == new.overall_quality_score
    assert set(new.to_dict()["camera_analysis"]["results"]) == set(DETECTORS)


def test_cli_checkpoint_free_json_and_invalid_config(tmp_path):
    path = tmp_path / "sample.png"
    Image.fromarray(gray()).save(path)
    args = [sys.executable, "-m", "src.camera_detectors", "-i", str(path),
            "--config", str(ROOT / "config/camera.yaml"), "--uniform-field"]
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert set(report["results"]) == set(DETECTORS)
    assert all(r["verdict"] == "not_detected" for r in report["results"].values())
    assert report["input"]["width"] == 256
    result = subprocess.run(args+["--roi", "0", "0", "10", "10"], cwd=ROOT,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2 and "at least 64" in result.stderr


def test_no_cnn_runtime_is_imported():
    result = subprocess.run([sys.executable, "-c",
        "import sys; from src.camera_detectors import DETECTORS; assert 'torch' not in sys.modules"],
        cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("mode", ["RGBA", "I;16", "F"])
def test_non_display_inputs_rejected_without_silent_conversion(mode):
    with pytest.raises(ValueError, match="RAW/HDR/alpha"):
        detect_noise(Image.new(mode, (64, 64)))


def test_region_limit_does_not_truncate_measured_coverage():
    rng = np.random.default_rng(8)
    image = encode(128+rng.normal(0, 12, (768, 768, 3)))
    result = detect_noise(image, uniform_field=True)
    assert len(result.regions) == 64 and result.regions_truncated
    assert result.metrics["tile_count"] == 144
    assert result.metrics["affected_area_ratio"] == 1


def test_cli_exif_orientation_and_malformed_yaml(tmp_path):
    source = Image.new("RGB", (128, 256), (128, 128, 128))
    exif = source.getexif()
    exif[274] = 6
    photo = tmp_path / "rotated.jpg"
    source.save(photo, exif=exif)
    output = tmp_path / "report.json"
    args = [sys.executable, "-m", "src.camera_detectors", "-i", str(photo), "-o", str(output)]
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert (report["input"]["width"], report["input"]["height"]) == (256, 128)
    assert report["results"]["noise"]["metrics"]["roi"] == [0, 0, 256, 128]
    bad = tmp_path / "bad.yaml"
    bad.write_text("detectors: [invalid")
    result = subprocess.run(args+["--config", str(bad)], cwd=ROOT,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 2 and "Traceback" not in result.stderr
