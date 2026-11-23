"""Camera flat-field diagnostics, independent of CNN weights.

Measurements operate on original-resolution, display-referred uint8 RGB images.
They flag candidates, not product PASS/FAIL. A caller must confirm a controlled
uniform scene; this module cannot infer illumination or scene intent from pixels.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
import yaml

VERSION = "camera-cv-1"
MAX_PIXELS = 40_000_000
MAX_REGIONS = 64


@dataclass
class CameraResult:
    detector: str
    verdict: str  # suspected / not_detected / inconclusive; never product PASS
    is_anomaly: bool | None
    metrics: dict[str, Any]
    thresholds: dict[str, float]
    regions: list[dict] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    algorithm_version: str = VERSION
    regions_truncated: bool = False

    def to_dict(self):
        return asdict(self)


@dataclass
class _Frame:
    rgb: np.ndarray
    roi: tuple[int, int, int, int]
    reasons: list[str]

    def region(self, x0, y0, x1, y1, value, kind):
        ox, oy, _, _ = self.roi
        return {"bbox": [int(x0 + ox), int(y0 + oy), int(x1 + ox), int(y1 + oy)],
                "value": float(value), "kind": kind}


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _frame(image, roi, uniform_field):
    if not isinstance(uniform_field, bool):
        raise ValueError("uniform_field must be a boolean")
    if isinstance(image, Image.Image):
        if image.mode not in ("RGB", "L"):
            raise ValueError("Use an opaque 8-bit RGB/L image; RAW/HDR/alpha require explicit conversion")
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Image exceeds 40 megapixels")
        rgb = np.asarray(image.convert("RGB"))
    else:
        rgb = np.asarray(image)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected uint8 RGB array with shape H x W x 3")
    h, w = rgb.shape[:2]
    if h * w > MAX_PIXELS:
        raise ValueError("Image exceeds 40 megapixels")
    if roi is None:
        roi = (0, 0, w, h)
    if len(roi) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in roi):
        raise ValueError("ROI must contain four integer pixel coordinates [x0,y0,x1,y1]")
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("ROI is outside the image or empty")
    if min(x1 - x0, y1 - y0) < 64:
        raise ValueError("ROI must be at least 64 x 64 pixels")
    rgb = rgb[y0:y1, x0:x1]
    reasons = [] if uniform_field else ["Controlled uniform scene has not been confirmed"]
    if float(np.median(rgb)) < 16:
        reasons.append("Image is too dark for these flat-field measurements")
    clipped = np.mean(np.any((rgb <= 1) | (rgb >= 254), axis=2))
    if clipped > .02:
        reasons.append("More than 2% of pixels have a clipped channel")
    return _Frame(rgb, tuple(int(v) for v in roi), reasons)


def _result(name, frame, anomaly, metrics, thresholds, regions=(), reasons=()):
    issues = frame.reasons + list(reasons)
    ordered = sorted(regions, key=lambda r: r["value"], reverse=True)
    return CameraResult(name, "inconclusive" if issues else "suspected" if anomaly else "not_detected",
                        None if issues else bool(anomaly),
                        {"roi": list(frame.roi), **metrics}, thresholds,
                        ordered[:MAX_REGIONS], issues, regions_truncated=len(ordered) > MAX_REGIONS)


def _tiles(rgb, size=64):
    h, w = rgb.shape[:2]
    # Distribute remainder: every source pixel belongs to a full-sized tile.
    ys = np.linspace(0, h, max(1, h // size) + 1, dtype=int)
    xs = np.linspace(0, w, max(1, w // size) + 1, dtype=int)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for x0, x1 in zip(xs[:-1], xs[1:]):
            yield x0, y0, x1, y1, rgb[y0:y1, x0:x1]


def detect_noise(image, *, roi=None, uniform_field=False, sigma_threshold=6.0):
    """Robust diagonal high-pass MAD estimate, in 8-bit code values.

    Reports RGB and luminance sigma. This is not sensor-electron noise or SNR;
    textured subjects, spatially correlated noise and ISP processing affect it.
    """
    threshold = _positive("sigma_threshold", sigma_threshold)
    frame = _frame(image, roi, uniform_field)
    estimates, regions, areas = [], [], []
    for x0, y0, x1, y1, tile in _tiles(frame.rgb):
        a = tile.astype(np.float32)
        # Unit L2 norm: independent Gaussian noise retains its sigma.
        residual = (a[:-1, :-1] - a[1:, :-1] - a[:-1, 1:] + a[1:, 1:]) / 2
        y = residual @ np.array([.2126, .7152, .0722], np.float32)
        samples = np.column_stack((residual.reshape(-1, 3), y.reshape(-1)))
        sigma = np.median(np.abs(samples - np.median(samples, axis=0)), axis=0) / .67448975
        estimates.append(sigma)
        value = float(np.max(sigma[:3]))
        areas.append(((x1-x0)*(y1-y0), value > threshold))
        if value > threshold:
            regions.append(frame.region(x0, y0, x1, y1, value, "noise"))
    estimates = np.array(estimates)
    affected = sum(area for area, bad in areas if bad) / sum(area for area, _ in areas)
    return _result("noise", frame, bool(regions), {
        "median_sigma_rgb": np.median(estimates[:, :3], axis=0).tolist(),
        "median_sigma_luma": float(np.median(estimates[:, 3])),
        "peak_tile_sigma_rgb": float(estimates[:, :3].max()),
        "affected_area_ratio": affected, "tile_count": len(estimates),
        "units": "8-bit code values; high-pass MAD estimate",
    }, {"sigma_threshold": threshold}, regions)


def _grid(rgb):
    h, w = rgb.shape[:2]
    ys, xs = np.linspace(0, h, 9, dtype=int), np.linspace(0, w, 9, dtype=int)
    colors = np.array([[np.median(rgb[y0:y1, x0:x1].reshape(-1, 3), axis=0)
                        for x0, x1 in zip(xs[:-1], xs[1:])]
                       for y0, y1 in zip(ys[:-1], ys[1:])], dtype=np.float32)
    return colors, xs, ys


def detect_color_uniformity(image, *, roi=None, uniform_field=False,
                            delta_ab_threshold=6.0, purple_a_threshold=6.0,
                            purple_b_threshold=3.0):
    """8x8 tile chroma deviation from robust field median, assuming sRGB.

    Purple candidates have positive delta-a and negative delta-b. Whole-frame
    casts and small spots below tile resolution need a reference/other method.
    """
    dt = _positive("delta_ab_threshold", delta_ab_threshold)
    at = _positive("purple_a_threshold", purple_a_threshold)
    bt = _positive("purple_b_threshold", purple_b_threshold)
    frame = _frame(image, roi, uniform_field)
    colors, xs, ys = _grid(frame.rgb)
    lab = cv2.cvtColor(colors / 255, cv2.COLOR_RGB2LAB)
    reference = np.median(lab[..., 1:].reshape(-1, 2), axis=0)
    delta = lab[..., 1:] - reference
    distances = np.linalg.norm(delta, axis=2)
    purple = (delta[..., 0] > at) & (delta[..., 1] < -bt)
    regions, affected, purple_area = [], 0, 0
    for j in range(8):
        for i in range(8):
            area = int((xs[i+1]-xs[i])*(ys[j+1]-ys[j]))
            if purple[j, i]:
                purple_area += area
            if distances[j, i] > dt or purple[j, i]:
                affected += area
                regions.append(frame.region(xs[i], ys[j], xs[i+1], ys[j+1], distances[j, i],
                                            "purple_patch" if purple[j, i] else "color_nonuniformity"))
    total = frame.rgb.shape[0]*frame.rgb.shape[1]
    return _result("color_uniformity", frame, bool(regions), {
        "reference_ab": reference.tolist(), "delta_ab_grid": distances.tolist(),
        "max_delta_ab": float(distances.max()), "purple_area_ratio": purple_area / total,
        "affected_area_ratio": affected / total, "units": "CIELAB chroma distance (not Delta-E 2000)",
    }, {"delta_ab_threshold": dt, "purple_a_threshold": at, "purple_b_threshold": bt}, regions)


def detect_vignetting(image, *, roi=None, uniform_field=False,
                      falloff_threshold=.20, max_corner_spread=.15):
    """Compare central 25% x 25% field with four 25% x 25% corners.

    At least three darkened corners and bounded corner asymmetry are required.
    Input is encoded RGB: this is code-value falloff, not calibrated optical EV.
    """
    threshold = _positive("falloff_threshold", falloff_threshold)
    spread_limit = _positive("max_corner_spread", max_corner_spread)
    if threshold >= 1 or spread_limit >= 1:
        raise ValueError("Vignetting ratio thresholds must be less than 1")
    frame = _frame(image, roi, uniform_field)
    colors, _, _ = _grid(frame.rgb)
    luma = colors @ np.array([.2126, .7152, .0722], np.float32)
    center = float(np.median(luma[3:5, 3:5]))
    corners = [float(np.median(a)) for a in (luma[:2, :2], luma[:2, -2:], luma[-2:, :2], luma[-2:, -2:])]
    losses = [(center-v)/max(center, 1) for v in corners]
    h, w = frame.rgb.shape[:2]
    boxes = [(0, 0, w//4, h//4), (3*w//4, 0, w, h//4),
             (0, 3*h//4, w//4, h), (3*w//4, 3*h//4, w, h)]
    regions = [frame.region(*box, loss, "corner_darkening")
               for box, loss in zip(boxes, losses) if loss > threshold]
    spread = max(losses)-min(losses)
    reasons = ["Asymmetric field: cannot distinguish lighting/shadow from optical falloff"] if spread > spread_limit else []
    return _result("vignetting", frame, len(regions) >= 3, {
        "center_luma": center, "corner_luma": corners,
        "corner_falloff_ratios": losses, "corner_order": ["top_left", "top_right", "bottom_left", "bottom_right"],
        "corner_spread": spread, "median_falloff_ratio": float(np.median(losses)),
        "units": "relative encoded-luminance drop",
    }, {"falloff_threshold": threshold, "max_corner_spread": spread_limit}, regions, reasons)


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def detect_stripes(image, *, roi=None, uniform_field=False, amplitude_threshold=.08):
    """Row/column luminance profiles; quadratic illumination trend removed.

    Detects axis-aligned periodic stripes or isolated bands >=2 pixels wide.
    Cannot attribute a band to lighting flicker, sensor, ISP or scene content.
    """
    threshold = _positive("amplitude_threshold", amplitude_threshold)
    frame = _frame(image, roi, uniform_field)
    # Process row-wise to avoid materializing multiple full-resolution float RGB arrays.
    y = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    level = max(float(np.median(y)), 1.)
    metrics, regions = {}, []
    h, w = y.shape
    for direction, axis in (("horizontal", 1), ("vertical", 0)):
        profile = np.median(y, axis=axis)
        coords = np.linspace(-1, 1, len(profile))
        residual = profile - np.polynomial.polynomial.polyval(
            coords, np.polynomial.polynomial.polyfit(coords, profile, 2))
        relative = residual / level
        power = np.abs(np.fft.rfft(relative - relative.mean())) ** 2
        power[:3] = 0  # A gradient/broad shading is not a periodic stripe.
        peak = int(np.argmax(power))
        concentration = float(power[peak] / power.sum()) if power.sum() > 1e-12 else 0.
        amplitude = float(np.percentile(relative, 95) - np.percentile(relative, 5))
        periodic = amplitude > threshold and concentration > .35
        bands = []
        for start, end in _runs(np.abs(relative) > threshold / 2):
            if end-start < 2:
                continue
            value = float(np.max(np.abs(relative[start:end])))
            bands.append([int(start), int(end)])
            box = (0, start, w, end) if direction == "horizontal" else (start, 0, end, h)
            regions.append(frame.region(*box, value, direction + "_band"))
        metrics[direction] = {"relative_p95_p05": amplitude, "periodic_candidate": periodic,
                              "dominant_period_pixels": float(len(profile)/peak) if periodic and peak else None,
                              "spectral_concentration": concentration, "band_count": len(bands)}
    return _result("stripes", frame, bool(regions), metrics,
                   {"amplitude_threshold": threshold}, regions)


DETECTORS = {"noise": detect_noise, "color_uniformity": detect_color_uniformity,
             "vignetting": detect_vignetting, "stripes": detect_stripes}


def analyze_camera_quality(image, config=None):
    """Run selected independent detectors, without loading any neural network.

    Config: roi, uniform_field, detectors={name: {enabled, thresholds...}}.
    Unknown keys fail explicitly, preventing silently ignored thresholds.
    """
    config = dict(config or {})
    unknown = set(config) - {"roi", "uniform_field", "detectors"}
    if unknown:
        raise ValueError(f"Unknown camera config keys: {sorted(unknown)}")
    selected = config.get("detectors", {name: {} for name in DETECTORS})
    if not isinstance(selected, dict) or not selected or set(selected) - DETECTORS.keys():
        raise ValueError("detectors must be a nonempty mapping of supported names")
    results = {}
    for name, options in selected.items():
        if not isinstance(options, dict):
            raise ValueError(f"{name} settings must be a mapping")
        options = dict(options)
        enabled = options.pop("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean")
        if enabled:
            results[name] = DETECTORS[name](image, roi=config.get("roi"),
                                          uniform_field=config.get("uniform_field", False), **options).to_dict()
    return {"algorithm_version": VERSION, "policy": "diagnostic_only", "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", required=True, help="Opaque 8-bit RGB/L image (no RAW/HDR)")
    parser.add_argument("-o", "--output", help="JSON report; stdout if omitted")
    parser.add_argument("--config", help="Camera detector YAML, independent of CNN config")
    parser.add_argument("--uniform-field", action="store_true", help="Confirm controlled uniform test scene")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    args = parser.parse_args()
    try:
        config = {}
        if args.config:
            config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("Camera config must be a mapping")
        if args.uniform_field:
            config["uniform_field"] = True
        if args.roi:
            config["roi"] = args.roi
        with Image.open(args.input) as original:
            if original.width * original.height > MAX_PIXELS:
                raise ValueError("Image exceeds 40 megapixels")
            image = ImageOps.exif_transpose(original)
            result = analyze_camera_quality(image, config)
            result["input"] = {"path": str(Path(args.input)), "width": image.width,
                               "height": image.height, "orientation": "EXIF normalized"}
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
    except (ValueError, TypeError, OSError, yaml.YAMLError) as exc:
        parser.exit(2, f"camera analysis: {exc}\n")


if __name__ == "__main__":
    main()
