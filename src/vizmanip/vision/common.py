"""Shared calibration file handling and timestamp-aware image/video input."""

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np


def positive(value: float, name: str) -> float:
    """Reject non-finite or non-positive physical sizes and thresholds."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and greater than zero")
    return value


def check_outputs(paths: list[Path], force: bool = False) -> None:
    """Check output destinations before writing, preserving existing files by default."""
    for path in paths:
        if path.exists() and (not force or not path.is_file()):
            raise FileExistsError(f"Output exists: {path}; choose another path or use --force")
        if not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, content: dict, force: bool = False) -> None:
    """Save human-readable metadata without NaN values or silent overwrites."""
    check_outputs([path], force)
    with path.open("w" if force else "x") as handle:
        json.dump(content, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_image(path: Path, image: np.ndarray, force: bool = False) -> None:
    """Encode a diagnostic image and report unsupported formats or write failures."""
    check_outputs([path], force)
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise ValueError(f"Could not encode image: {path}")
    with path.open("wb" if force else "xb") as handle:
        handle.write(encoded.tobytes())


def read_image(path: Path) -> np.ndarray:
    """Read stored pixel orientation consistently, ignoring phone EXIF auto-rotation."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


@dataclass
class Frame:
    """One decoded frame with its source and original presentation timestamp."""

    image: np.ndarray
    source: str
    index: int
    time_s: float | None
    source_time_s: float | None


def video_frames(path: Path, interval_s: float = 0.0) -> Iterator[Frame]:
    """Decode frames using presentation timestamps rather than assumed frame rates."""
    if not math.isfinite(interval_s) or interval_s < 0:
        raise ValueError("Sampling interval must be finite and nonnegative")
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")
    first_time = None
    previous_time = None
    last_yield = -math.inf
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        for index, decoded in enumerate(container.decode(video=0)):
            timestamp = decoded.time
            if timestamp is None or not math.isfinite(timestamp):
                raise ValueError(f"Video frame {index} has no usable presentation timestamp")
            if previous_time is not None and timestamp <= previous_time:
                raise ValueError(f"Video timestamps are not strictly increasing at frame {index}")
            previous_time = timestamp
            if first_time is None:
                first_time = timestamp
            elapsed = timestamp - first_time
            if elapsed + 1e-9 < last_yield + interval_s:
                continue
            last_yield = elapsed
            yield Frame(decoded.to_ndarray(format="bgr24"), str(path), index, elapsed, timestamp)
    if first_time is None:
        raise ValueError(f"No decodable frames in {path}")


def image_frames(paths: list[Path]) -> Iterator[Frame]:
    """Expand image directories into deterministic, individually identified frames."""
    files = []
    for path in paths:
        if path.is_dir():
            files.extend(
                sorted(p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
            )
        else:
            files.append(path)
    if not files:
        raise ValueError("No PNG or JPEG calibration images were found")
    for index, path in enumerate(files):
        yield Frame(read_image(path), str(path), index, None, None)


def require_image_size(image: np.ndarray, expected: tuple[int, int]) -> None:
    """Reject resolution changes instead of silently rescaling calibrated intrinsics."""
    actual = (image.shape[1], image.shape[0])
    if actual != expected:
        raise ValueError(
            f"Image size {actual} differs from calibration size {expected}. "
            "Use the same lens, resolution, crop, zoom, and stored orientation; "
            "recalibrate if changed."
        )
