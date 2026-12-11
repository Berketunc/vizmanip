"""Metric square-marker poses with explicit coordinate frames and ambiguity diagnostics."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vizmanip.vision.camera import CameraCalibration
from vizmanip.vision.common import positive, require_image_size, write_json
from vizmanip.vision.targets import aruco_dictionary


@dataclass
class MarkerPose:
    """A marker-to-camera transform and pixel-based pose-quality measurements."""

    rvec: np.ndarray
    tvec: np.ndarray
    transform: np.ndarray
    rms_px: float
    alternative_rms_px: float | None
    ambiguous: bool


def square_points(length_m: float) -> np.ndarray:
    """Return IPPE-square corners: top-left first, with marker +x right and +y up."""
    half = positive(length_m, "Marker edge") / 2
    return np.array(
        [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float64
    )


def detect_markers(image: np.ndarray, dictionary_name: str) -> dict[int, np.ndarray]:
    """Detect refined corners and reject repeated IDs identifying two physical markers."""
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dictionary(dictionary_name), parameters)
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return {}
    identifiers = ids.ravel().tolist()
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(
            "Duplicate ArUco IDs in the image; each visible marker must have a unique ID"
        )
    return {
        identifier: points.reshape(4, 2)
        for identifier, points in zip(identifiers, corners, strict=True)
    }


def estimate_pose(
    corners: np.ndarray,
    camera: CameraCalibration,
    length_m: float,
) -> MarkerPose:
    """Solve both planar pose candidates, enforce positive depth, and expose ambiguous solutions."""
    points = square_points(length_m)
    pixels = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    if not np.isfinite(pixels).all():
        raise ValueError("Marker corners must be finite")
    try:
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            points, pixels, camera.camera_matrix, camera.distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        solutions = list(zip(rvecs, tvecs, strict=True))
    except cv2.error:
        solutions = []
    # IPPE has a singular case for exactly frontal squares; the iterative solver handles it.
    try:
        success, iterative_rvec, iterative_tvec = cv2.solvePnP(
            points, pixels, camera.camera_matrix, camera.distortion, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if success:
            solutions.append((iterative_rvec, iterative_tvec))
    except cv2.error:
        pass
    candidates = []
    for rvec, tvec in solutions:
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            continue
        rotation = cv2.Rodrigues(rvec)[0]
        if np.any((points @ rotation.T + tvec.ravel())[:, 2] <= 0):
            continue
        projected, _ = cv2.projectPoints(
            points, rvec, tvec, camera.camera_matrix, camera.distortion
        )
        rms = float(np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - pixels) ** 2, axis=1))))
        candidates.append((rms, rvec, tvec, rotation))
    if not candidates:
        raise ValueError("No finite marker pose with all corners in front of the camera")
    candidates.sort(key=lambda candidate: candidate[0])  # Rank poses by their pixel residual.
    rms, rvec, tvec, rotation = candidates[0]
    alternative = None
    ambiguous = False
    for other_rms, _, _, other_rotation in candidates[1:]:
        angle = np.degrees(
            np.arccos(np.clip((np.trace(rotation.T @ other_rotation) - 1) / 2, -1, 1))
        )
        # Near-identical iterative/IPPE solutions are one pose, not planar ambiguity.
        if angle > 5.0:
            alternative = other_rms
            ambiguous = bool(alternative - rms < 0.25)
            break
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, tvec.ravel()
    return MarkerPose(rvec.ravel(), tvec.ravel(), transform, rms, alternative, ambiguous)


def marker_overlay(
    image: np.ndarray,
    detections: dict[int, np.ndarray],
    camera: CameraCalibration | None = None,
    pose: MarkerPose | None = None,
    axis_m: float = 0.05,
) -> np.ndarray:
    """Draw detected IDs and optional calibrated axes without modifying the source image."""
    overlay = image.copy()
    if detections:
        cv2.aruco.drawDetectedMarkers(
            overlay,
            [corners.reshape(1, 4, 2) for corners in detections.values()],
            np.asarray(list(detections), dtype=np.int32).reshape(-1, 1),
        )
    if camera is not None and pose is not None:
        cv2.drawFrameAxes(
            overlay, camera.camera_matrix, camera.distortion, pose.rvec, pose.tvec, axis_m
        )
    return overlay


def calibrate_workspace(
    image: np.ndarray,
    camera: CameraCalibration,
    output: Path,
    dictionary: str = "DICT_4X4_50",
    marker_id: int = 0,
    marker_m: float = 0.1,
    reference_height_m: float = 0.0,
    max_rms_px: float = 2.0,
    force: bool = False,
) -> tuple[dict, np.ndarray]:
    """Define a +z-up table frame from a flat marker seen by the fixed calibrated camera."""
    require_image_size(image, camera.image_size)
    positive(max_rms_px, "Maximum RMS")
    if not np.isfinite(reference_height_m) or reference_height_m < 0:
        raise ValueError("Reference-marker height must be finite and nonnegative")
    detections = detect_markers(image, dictionary)
    if marker_id not in detections:
        raise ValueError(
            f"Reference marker ID {marker_id} was not detected; found {list(detections)}"
        )
    pose = estimate_pose(detections[marker_id], camera, marker_m)
    if pose.rms_px > max_rms_px or pose.ambiguous:
        raise ValueError(
            f"Reference pose unreliable (RMS {pose.rms_px:.3f} px, ambiguous={pose.ambiguous}). "
            "Use a sharper reference image with an oblique view of the marker."
        )
    table_from_marker = np.eye(4)
    table_from_marker[2, 3] = reference_height_m
    table_from_camera = table_from_marker @ np.linalg.inv(pose.transform)
    if table_from_camera[2, 3] <= reference_height_m:
        raise ValueError(
            "Reference marker must lie flat, printed face up, with the camera above it"
        )
    result = {
        "schema_version": 1,
        "length_unit": "metre",
        "camera_fingerprint": camera.fingerprint(),
        "image_size": list(camera.image_size),
        "dictionary": dictionary,
        "reference_marker_id": marker_id,
        "reference_marker_length_m": marker_m,
        "reference_marker_height_m": reference_height_m,
        "reprojection_rms_px": pose.rms_px,
        "alternative_rms_px": pose.alternative_rms_px,
        "T_table_camera": table_from_camera.tolist(),
        "T_camera_table": np.linalg.inv(table_from_camera).tolist(),
        "table_axes": "+x printed marker right, +y printed marker top, +z out of printed face",
        "table_origin": "On the tabletop vertically below the reference marker centre",
        "transform_convention": "T_A_B maps frame B coordinates into frame A",
        "T_simulation_table": None,
        "note": "Keep the camera fixed after this capture; simulation alignment is pending.",
    }
    write_json(output, result, force)
    return result, marker_overlay(image, detections, camera, pose, marker_m / 2)


def load_workspace(path: Path, camera: CameraCalibration) -> np.ndarray:
    """Load a proper rigid camera-to-table transform tied to the same numeric intrinsics."""
    import json

    with path.open() as handle:
        data = json.load(handle)
    if data.get("schema_version") != 1 or data.get("length_unit") != "metre":
        raise ValueError("Unsupported workspace schema or units")
    if data.get("camera_fingerprint") != camera.fingerprint():
        raise ValueError(
            "Workspace was calibrated with different camera intrinsics; recalibrate it"
        )
    transform = np.asarray(data["T_table_camera"], dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("Workspace transform must be a finite 4x4 matrix")
    rotation = transform[:3, :3]
    if (
        not np.allclose(transform[3], [0, 0, 0, 1])
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)
    ):
        raise ValueError("Workspace transform must contain a proper rigid rotation")
    return transform
