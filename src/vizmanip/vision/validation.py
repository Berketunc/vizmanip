"""Measure stationary-marker tracking error and jitter against known positions or heights."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation

from vizmanip.vision.camera import CameraCalibration
from vizmanip.vision.common import (
    check_outputs,
    positive,
    require_image_size,
    video_frames,
    write_image,
    write_json,
)
from vizmanip.vision.markers import detect_markers, estimate_pose, load_workspace, marker_overlay


def stationary_statistics(
    positions: np.ndarray,
    expected_position: np.ndarray | None = None,
    expected_height: float | None = None,
) -> dict:
    """Report positional bias and sample jitter in metres without calling them pose confidence."""
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) < 2:
        raise ValueError("At least two valid stationary 3D samples are required")
    if not np.isfinite(positions).all():
        raise ValueError("Stationary positions must be finite")
    mean = positions.mean(axis=0)
    deviations = np.linalg.norm(positions - mean, axis=1)
    result = {
        "sample_count": len(positions),
        "mean_position_m": mean.tolist(),
        "std_position_m": positions.std(axis=0, ddof=1).tolist(),
        "jitter_rms_m": float(np.sqrt(np.mean(deviations**2))),
        "jitter_p95_m": float(np.percentile(deviations, 95)),
        "max_step_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).max()),
        "position_error_m": None,
        "position_rmse_m": None,
        "height_error_m": None,
        "height_rmse_m": None,
    }
    if expected_position is not None:
        expected = np.asarray(expected_position, dtype=np.float64)
        if expected.shape != (3,) or not np.isfinite(expected).all():
            raise ValueError("Expected position must be three finite coordinates")
        result["position_error_m"] = float(np.linalg.norm(mean - expected))
        result["position_rmse_m"] = float(
            np.sqrt(np.mean(np.sum((positions - expected) ** 2, axis=1)))
        )
    if expected_height is not None:
        if not np.isfinite(expected_height):
            raise ValueError("Expected height must be finite")
        result["height_error_m"] = float(mean[2] - expected_height)
        result["height_rmse_m"] = float(np.sqrt(np.mean((positions[:, 2] - expected_height) ** 2)))
    return result


def plot_positions(times: list[float], positions: np.ndarray, path: Path, frame: str) -> None:
    """Save raw XYZ traces with timestamp gaps intact to expose jitter and tracking loss."""
    figure = Figure(figsize=(9, 5), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots(3, 1, sharex=True)
    for index, axis in enumerate(axes):
        axis.plot(times, positions[:, index] * 1000)
        axis.set_ylabel(f"{'xyz'[index]} (mm)")
        axis.grid(True, alpha=0.3)
    axes[0].set_title(f"Raw marker-centre position in {frame} frame (stationary check)")
    axes[-1].set_xlabel("Time from first video frame (s)")
    canvas.print_png(str(path))


def validate_marker_video(
    video: Path,
    camera: CameraCalibration,
    output: Path,
    workspace: Path | None = None,
    dictionary: str = "DICT_4X4_50",
    marker_id: int = 0,
    marker_m: float = 0.1,
    expected_position: np.ndarray | None = None,
    expected_height: float | None = None,
    max_error_m: float = 0.01,
    max_jitter_m: float = 0.005,
    max_rms_px: float = 2.0,
    min_valid_fraction: float = 0.9,
    sample_seconds: float = 0.1,
    force: bool = False,
) -> dict:
    """Evaluate a stationary clip, retaining missing/ambiguous poses and all pass/fail reasons."""
    for value, name in (
        (marker_m, "Marker edge"),
        (max_error_m, "Maximum spatial error"),
        (max_jitter_m, "Maximum jitter"),
        (max_rms_px, "Maximum pixel RMS"),
        (sample_seconds, "Sampling interval"),
    ):
        positive(value, name)
    if not 0 < min_valid_fraction <= 1:
        raise ValueError("Minimum valid fraction must be in (0, 1]")
    if expected_height is not None and workspace is None:
        raise ValueError("An expected tabletop height requires --workspace")
    if expected_position is not None:
        expected_position = np.asarray(expected_position, dtype=float)
        if expected_position.shape != (3,) or not np.isfinite(expected_position).all():
            raise ValueError("Expected position must contain three finite coordinates")
    if expected_height is not None and not np.isfinite(expected_height):
        raise ValueError("Expected height must be finite")
    table_from_camera = load_workspace(workspace, camera) if workspace is not None else np.eye(4)
    coordinate_frame = "table" if workspace is not None else "camera"
    paths = {
        name: output / name
        for name in ("poses.csv", "report.json", "positions.png", "marker-overlay.jpg")
    }
    check_outputs(list(paths.values()), force)
    # Remove only an explicitly replaceable overlay so failed reruns cannot leave an old preview.
    if force and paths["marker-overlay.jpg"].exists():
        paths["marker-overlay.jpg"].unlink()
    valid_positions, raw_positions, times, rows = [], [], [], []
    rms_values = []
    preview_written = False
    for frame in video_frames(video, sample_seconds):
        require_image_size(frame.image, camera.image_size)
        detections = detect_markers(frame.image, dictionary)
        pose = None
        position = np.full(3, np.nan)
        quaternion = np.full(4, np.nan)
        status = "missing"
        if marker_id in detections:
            try:
                pose = estimate_pose(detections[marker_id], camera, marker_m)
            except ValueError:
                status = "pose_failed"
            if pose is not None:
                transformed = table_from_camera @ pose.transform
                position = transformed[:3, 3]
                quaternion = Rotation.from_matrix(transformed[:3, :3]).as_quat()
                status = (
                    "ambiguous"
                    if pose.ambiguous
                    else ("high_reprojection_error" if pose.rms_px > max_rms_px else "valid")
                )
        if status == "valid":
            valid_positions.append(position)
            rms_values.append(pose.rms_px)
        raw_positions.append(position if status == "valid" else np.full(3, np.nan))
        times.append(frame.time_s)
        rows.append(
            {
                "frame_index": frame.index,
                "time_s": frame.time_s,
                "source_time_s": frame.source_time_s,
                "status": status,
                "valid": int(status == "valid"),
                "coordinate_frame": coordinate_frame,
                **dict(zip(("x_m", "y_m", "z_m"), position, strict=True)),
                **dict(zip(("qx", "qy", "qz", "qw"), quaternion, strict=True)),
                "reprojection_rms_px": pose.rms_px if pose else None,
                "alternative_rms_px": pose.alternative_rms_px if pose else None,
            }
        )
        if not preview_written and pose is not None:
            overlay = marker_overlay(frame.image, detections, camera, pose, marker_m / 2)
            write_image(paths["marker-overlay.jpg"], overlay, force)
            preview_written = True
    if not rows:
        raise ValueError("No video samples were decoded")
    stability_failures = []
    accuracy_failures = []
    fraction = len(valid_positions) / len(rows)
    if fraction < min_valid_fraction:
        stability_failures.append(
            f"Valid sample fraction {fraction:.1%} is below {min_valid_fraction:.1%}"
        )
    statistics = None
    if len(valid_positions) >= 2:
        statistics = stationary_statistics(
            np.asarray(valid_positions), expected_position, expected_height
        )
        if statistics["jitter_rms_m"] > max_jitter_m:
            stability_failures.append("Stationary positional jitter exceeds the requested limit")
        if expected_position is not None and statistics["position_rmse_m"] > max_error_m:
            accuracy_failures.append(
                "Measured position RMSE exceeds the requested spatial-error limit"
            )
        if expected_height is not None and statistics["height_rmse_m"] > max_error_m:
            accuracy_failures.append(
                "Measured height RMSE exceeds the requested spatial-error limit"
            )
    else:
        stability_failures.append(
            "Fewer than two valid poses; stationary statistics cannot be calculated"
        )
    failures = stability_failures + accuracy_failures
    measurement_supplied = expected_position is not None or expected_height is not None
    report = {
        "schema_version": 1,
        "video": str(video),
        "coordinate_frame": coordinate_frame,
        "camera_fingerprint": camera.fingerprint(),
        "dictionary": dictionary,
        "marker_id": marker_id,
        "marker_length_m": marker_m,
        "tracked_point": "Printed marker centre, not book centre",
        "total_samples": len(rows),
        "valid_fraction": fraction,
        "status_counts": {
            status: sum(row["status"] == status for row in rows)
            for status in sorted({row["status"] for row in rows})
        },
        "statistics": statistics,
        "expected_position_m": (
            expected_position.tolist() if expected_position is not None else None
        ),
        "expected_height_m": expected_height,
        "limits": {
            "max_error_m": max_error_m,
            "max_jitter_m": max_jitter_m,
            "max_rms_px": max_rms_px,
            "min_valid_fraction": min_valid_fraction,
        },
        "mean_reprojection_rms_px": float(np.mean(rms_values)) if rms_values else None,
        "passed": not failures,
        "stability_passed": not stability_failures,
        "spatial_accuracy_passed": not failures if measurement_supplied else None,
        "failures": failures,
        "note": "Keep the marker stationary. Repeat at multiple measured positions and heights. "
        "Missing samples are not interpolated; pixel residuals are not confidence scores.",
    }
    with paths["poses.csv"].open("w" if force else "x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(paths["report.json"], report, force)
    plot_positions(times, np.asarray(raw_positions), paths["positions.png"], coordinate_frame)
    return report
