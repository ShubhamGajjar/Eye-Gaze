"""Image-quality measures and the sync-flash latency check."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd


def luminance(img_rgb: np.ndarray) -> float:
    small = cv2.resize(img_rgb, (64, 48), interpolation=cv2.INTER_AREA)
    return float(np.mean(small @ np.array([0.2126, 0.7152, 0.0722])))


def region_stats(img_rgb: np.ndarray, box: np.ndarray) -> dict[str, float]:
    """Exposure of a region (face bbox). Ratios and clipping only — no absolute brightness
    thresholds, which would wrongly penalise darker skin."""
    h, w = img_rgb.shape[:2]
    x0, y0, x1, y1 = np.clip(box, 0, [w - 1, h - 1, w - 1, h - 1]).astype(int)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return {}
    crop = img_rgb[y0:y1, x0:x1] @ np.array([0.2126, 0.7152, 0.0722])
    half = crop.shape[1] // 2
    left, right = crop[:, :half].mean(), crop[:, half:].mean()
    return {
        "face_luminance": float(crop.mean()),
        "face_clipped": float((crop > 250).mean()),
        "face_crushed": float((crop < 12).mean()),
        "side_light_ratio": float(max(left, right) / max(1.0, min(left, right))),
    }


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian — higher is sharper (compare within a session)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def flash_latency(
    frames_t: np.ndarray, frames_lum: np.ndarray, flash_onsets: np.ndarray, window_ms: float = 600.0
) -> list[dict[str, float | None]]:
    """For each white sync flash, delay until the frames brighten (display + camera + clock).

    A consistent value (typically 30–120 ms) means frame and stimulus clocks are aligned;
    use it as ``display_latency_ms`` when building labels if it is large.
    """
    out = []
    for t_on in flash_onsets:
        before = frames_lum[(frames_t >= t_on - 500) & (frames_t < t_on)]
        mask = (frames_t >= t_on) & (frames_t < t_on + window_ms)
        after_t, after = frames_t[mask], frames_lum[mask]
        if len(before) < 2 or len(after) < 2:
            out.append({"flash_t_ms": float(t_on), "latency_ms": None, "contrast": None})
            continue
        base, peak = float(np.median(before)), float(after.max())
        if peak - base < 5:
            out.append({"flash_t_ms": float(t_on), "latency_ms": None, "contrast": peak - base})
            continue
        first = after_t[np.argmax(after >= base + 0.5 * (peak - base))]
        out.append({"flash_t_ms": float(t_on), "latency_ms": float(first - t_on), "contrast": peak - base})
    return out


def flash_onsets(events: pd.DataFrame) -> np.ndarray:
    return events.loc[events["event"] == "sync_flash_on", "t_ms"].to_numpy(np.float64)
