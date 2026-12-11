"""Estimate and persist pinhole-camera intrinsics from diverse checkerboard views."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from vizmanip.vision.common import (
    Frame,
    check_outputs,
    positive,
    require_image_size,
    write_image,
    write_json,
)
from vizmanip.vision.targets import checkerboard_points


@dataclass
class CameraCalibration:
    """Intrinsics plus the exact pixel dimensions and provenance of their calibration."""

    camera_matrix: np.ndarray
    distortion: np.ndarray
    image_size: tuple[int, int]
    rms_px: float
    metadata: dict

    def validate(self) -> None:
        """Reject malformed, non-finite, or physically invalid calibration parameters."""
        matrix = np.asarray(self.camera_matrix)
        distortion = np.asarray(self.distortion)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("Camera matrix must be a finite 3x3 array")
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or not np.allclose(matrix[2], [0, 0, 1]):
            raise ValueError("Camera matrix has invalid focal lengths or homogeneous row")
        if distortion.size not in {4, 5, 8, 12, 14} or not np.isfinite(distortion).all():
            raise ValueError("Invalid pinhole distortion coefficients")
        if len(self.image_size) != 2 or any(
            not isinstance(size, (int, np.integer)) or size <= 0 for size in self.image_size
        ):
            raise ValueError("Image dimensions must be two positive integers")
        if not np.isfinite(self.rms_px) or self.rms_px < 0:
            raise ValueError("Calibration RMS must be finite and nonnegative")

    def fingerprint(self) -> str:
        """Identify the numeric camera calibration so workspace transforms cannot be mixed up."""
        self.validate()
        digest = hashlib.sha256()
        for values in (self.camera_matrix, self.distortion.ravel(), self.image_size):
            digest.update(np.asarray(values, dtype="<f8").tobytes())
        return digest.hexdigest()

    def save(self, path: Path, force: bool = False) -> None:
        """Save arrays and JSON metadata as an NPZ that never requires pickle loading."""
        self.validate()
        if path.suffix.lower() != ".npz":
            raise ValueError("Camera calibration output must end in .npz")
        check_outputs([path], force)
        with path.open("wb" if force else "xb") as handle:
            np.savez_compressed(
                handle,
                schema_version=1,
                camera_matrix=self.camera_matrix,
                distortion=self.distortion,
                image_size=self.image_size,
                rms_px=self.rms_px,
                metadata_json=json.dumps(self.metadata, allow_nan=False),
            )

    @classmethod
    def load(cls, path: Path) -> "CameraCalibration":
        """Load and validate an explicitly versioned pinhole calibration without pickle."""
        with np.load(path, allow_pickle=False) as data:
            if int(data["schema_version"]) != 1:
                raise ValueError("Unsupported camera calibration schema")
            result = cls(
                data["camera_matrix"].astype(np.float64),
                data["distortion"].astype(np.float64),
                tuple(data["image_size"].tolist()),
                float(data["rms_px"]),
                json.loads(str(data["metadata_json"])),
            )
        result.validate()
        return result


def detect_checkerboard(image: np.ndarray, columns: int, rows: int) -> np.ndarray | None:
    """Detect a full inner-corner grid and refine its coordinates at original resolution."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 1600 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale) if scale < 1 else gray
    found, corners = cv2.findChessboardCornersSB(
        small, (columns, rows), flags=cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not found:
        return None
    corners[:, :, 0] *= gray.shape[1] / small.shape[1]
    corners[:, :, 1] *= gray.shape[0] / small.shape[0]
    return cv2.cornerSubPix(
        gray,
        corners.astype(np.float32),
        (5, 5),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
    )


def fit_camera(
    image_points: list[np.ndarray],
    image_size: tuple[int, int],
    columns: int,
    rows: int,
    square_m: float,
) -> tuple[CameraCalibration, np.ndarray]:
    """Fit intrinsics and calculate per-view pixel RMS without discarding bad views silently."""
    object_points = checkerboard_points(columns, rows, square_m)
    if len(image_points) < 3:
        raise ValueError("At least three distinct checkerboard views are required")
    views = [np.asarray(points, dtype=np.float32).reshape(-1, 1, 2) for points in image_points]
    if any(len(view) != len(object_points) or not np.isfinite(view).all() for view in views):
        raise ValueError("Each view must contain the complete finite checkerboard corner grid")
    rms, matrix, distortion, rvecs, tvecs = cv2.calibrateCamera(
        [object_points] * len(views), views, image_size, None, None
    )
    errors = []
    normals = []
    for points, rvec, tvec in zip(views, rvecs, tvecs, strict=True):
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, matrix, distortion)
        errors.append(float(np.sqrt(np.mean(np.sum((points - projected) ** 2, axis=2)))))
        normals.append(cv2.Rodrigues(rvec)[0][:, 2])
    normals = np.asarray(normals)
    # Absolute dot products ignore the checkerboard's equivalent front/back axis sign.
    maximum_tilt = float(np.degrees(np.arccos(np.clip(np.abs(normals @ normals.T), 0, 1))).max())
    calibration = CameraCalibration(
        matrix,
        distortion,
        image_size,
        float(rms),
        {
            "created_utc": datetime.now(UTC).isoformat(),
            "opencv_version": cv2.__version__,
            "model": "OpenCV pinhole, five distortion coefficients",
            "length_unit": "metre",
            "inner_columns": columns,
            "inner_rows": rows,
            "square_m": square_m,
            "view_count": len(views),
            "per_view_rms_px": errors,
            "maximum_normal_separation_deg": maximum_tilt,
        },
    )
    calibration.validate()
    return calibration, np.asarray(errors)


def calibrate_camera(
    frames: Iterator[Frame],
    output: Path,
    columns: int = 9,
    rows: int = 6,
    square_mm: float = 25.0,
    min_views: int = 12,
    max_views: int = 60,
    max_rms_px: float = 2.0,
    force: bool = False,
) -> dict:
    """Select distinct views, fit intrinsics, and save diagnostics before accepting a fit."""
    checkerboard_points(columns, rows, square_mm / 1000)
    positive(max_rms_px, "Maximum RMS")
    if min_views < 3 or max_views < min_views:
        raise ValueError("Require 3 <= minimum views <= maximum views")
    if output.suffix.lower() != ".npz":
        raise ValueError("Camera calibration output must end in .npz")
    report_path = output.with_suffix(".json")
    overlay_path = output.with_name(output.stem + "_corners.jpg")
    check_outputs([output, report_path, overlay_path], force)
    selected, observations = [], []
    image_size = None
    sample_image = None
    inspected = 0
    # Closing a video-backed iterator also closes its decoder when the view limit is reached.
    try:
        for frame in frames:
            inspected += 1
            if image_size is None:
                image_size = (frame.image.shape[1], frame.image.shape[0])
            require_image_size(frame.image, image_size)
            corners = detect_checkerboard(frame.image, columns, rows)
            if corners is None:
                continue
            diagonal = np.hypot(*image_size)
            if any(
                np.sqrt(np.mean((corners - previous) ** 2)) / diagonal < 0.015
                for previous in selected
            ):
                continue
            selected.append(corners)
            observations.append(
                {
                    "source": frame.source,
                    "frame_index": frame.index,
                    "time_s": frame.time_s,
                    "source_time_s": frame.source_time_s,
                }
            )
            if sample_image is None:
                sample_image = frame.image.copy()
                cv2.drawChessboardCorners(sample_image, (columns, rows), corners, True)
            if len(selected) >= max_views:
                break
    finally:
        if hasattr(frames, "close"):
            frames.close()
    if len(selected) < min_views:
        raise ValueError(
            f"Found {len(selected)} distinct checkerboard views from {inspected} samples; "
            f"need {min_views}. Move and tilt the board, keeping the full grid visible."
        )
    calibration, errors = fit_camera(selected, image_size, columns, rows, square_mm / 1000)
    calibration.metadata["views"] = observations
    failures = []
    if calibration.rms_px > max_rms_px or float(errors.max()) > max_rms_px:
        failures.append(f"Overall or per-view reprojection RMS exceeds {max_rms_px:g} pixels")
    if calibration.metadata["maximum_normal_separation_deg"] < 10:
        failures.append(
            "Board orientations lack diversity: include views tilted in both directions"
        )
    report = {
        **calibration.metadata,
        "image_size": image_size,
        "rms_px": calibration.rms_px,
        "samples_inspected": inspected,
        "accepted": not failures,
        "failures": failures,
        "note": "Pixel reprojection error is not spatial accuracy; validate known heights.",
    }
    if failures:
        # Preserve the accepted calibration and its diagnostics when a forced rerun fails.
        report_path = output.with_name(output.stem + "_rejected.json")
        overlay_path = output.with_name(output.stem + "_rejected_corners.jpg")
        check_outputs([report_path, overlay_path], force)
    write_json(report_path, report, force)
    write_image(overlay_path, sample_image, force)
    if failures:
        raise ValueError(
            f"Calibration rejected: {'; '.join(failures)}. No new calibration saved. "
            f"Inspect {report_path}"
        )
    calibration.save(output, force)
    return report
