"""Geometry and file-level regressions for the calibration workflow, using no real camera."""

import ast
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from vizmanip.cli import build_parser, extract_frame, tracking_defaults
from vizmanip.vision.camera import CameraCalibration, calibrate_camera, fit_camera
from vizmanip.vision.common import Frame, read_image, require_image_size, video_frames
from vizmanip.vision.markers import (
    calibrate_workspace,
    detect_markers,
    estimate_pose,
    load_workspace,
    square_points,
)
from vizmanip.vision.targets import checkerboard_points, generate_target, marker_image
from vizmanip.vision.validation import stationary_statistics, validate_marker_video


def synthetic_camera() -> CameraCalibration:
    """Provide known intrinsics at a modest image size for deterministic geometry tests."""
    return CameraCalibration(
        np.array([[800.0, 0, 480], [0, 820.0, 360], [0, 0, 1]]),
        np.zeros(5),
        (960, 720),
        0.0,
        {"source": "synthetic test"},
    )


def marker_pose() -> tuple[np.ndarray, np.ndarray]:
    """Define a face-up marker viewed obliquely from a camera above the tabletop."""
    rotation = Rotation.from_euler("xyz", [155, 12, 8], degrees=True).as_rotvec()
    return rotation, np.array([0.025, -0.015, 0.65])


def render_marker(camera: CameraCalibration, length_m: float = 0.1) -> np.ndarray:
    """Project a genuine encoded marker into a known perspective camera image."""
    rvec, tvec = marker_pose()
    projected, _ = cv2.projectPoints(
        square_points(length_m), rvec, tvec, camera.camera_matrix, camera.distortion
    )
    pattern = marker_image("DICT_4X4_50", 0)
    source = np.array([[0, 0], [599, 0], [599, 599], [0, 599]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(source, projected.reshape(4, 2).astype(np.float32))
    gray = cv2.warpPerspective(
        pattern, homography, camera.image_size, flags=cv2.INTER_NEAREST, borderValue=255
    )
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def render_checkerboard(
    camera: CameraCalibration, rvec: np.ndarray, tvec: np.ndarray
) -> np.ndarray:
    """Rasterize a 9x6-inner-corner board from known geometry for detector integration tests."""
    image = np.full((camera.image_size[1], camera.image_size[0], 3), 255, dtype=np.uint8)
    for row in range(-1, 6):
        for column in range(-1, 9):
            if (row + column) % 2:
                continue
            vertices = np.array(
                [
                    [column, row, 0],
                    [column + 1, row, 0],
                    [column + 1, row + 1, 0],
                    [column, row + 1, 0],
                ],
                dtype=float,
            )
            pixels, _ = cv2.projectPoints(
                vertices * 0.025, rvec, tvec, camera.camera_matrix, camera.distortion
            )
            cv2.fillConvexPoly(image, np.round(pixels).astype(np.int32), (0, 0, 0))
    return image


def write_video(path: Path, images: list[np.ndarray], pts: list[int] | None = None) -> None:
    """Encode a lossless test clip with optional irregular presentation timestamps."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("ffv1", rate=25)
        stream.width, stream.height = images[0].shape[1], images[0].shape[0]
        stream.pix_fmt = "bgr0"
        stream.time_base = Fraction(1, 1000)
        for index, image in enumerate(images):
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = pts[index] if pts is not None else index * 40
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class CalibrationTests(unittest.TestCase):
    """Exercise actual solvers, detectors, persisted files, and CLI failure behavior."""

    def setUp(self) -> None:
        """Give each test an isolated output directory and known camera model."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.camera = synthetic_camera()

    def test_fit_recovers_known_intrinsics(self) -> None:
        """Recover metric intrinsics from noisy 3D projections across varied board poses."""
        rng = np.random.default_rng(4)
        grid = checkerboard_points(9, 6, 0.025)
        views = []
        for _ in range(24):
            rvec = rng.uniform(-0.45, 0.45, 3)
            tvec = np.array(
                [rng.uniform(-0.15, -0.03), rng.uniform(-0.12, -0.02), rng.uniform(0.5, 0.9)]
            )
            pixels, _ = cv2.projectPoints(
                grid, rvec, tvec, self.camera.camera_matrix, self.camera.distortion
            )
            views.append(pixels + rng.normal(0, 0.025, pixels.shape))
        result, errors = fit_camera(views, self.camera.image_size, 9, 6, 0.025)
        np.testing.assert_allclose(result.camera_matrix, self.camera.camera_matrix, atol=1.0)
        self.assertLess(result.rms_px, 0.05)
        self.assertEqual(len(errors), 24)

    def test_camera_file_round_trip_and_validation(self) -> None:
        """Round-trip pickle-free calibration files and reject malformed intrinsics."""
        path = self.root / "camera.npz"
        self.camera.save(path)
        restored = CameraCalibration.load(path)
        self.assertEqual(restored.fingerprint(), self.camera.fingerprint())
        with self.assertRaises(FileExistsError):
            self.camera.save(path)
        restored.camera_matrix[0, 0] = -1
        with self.assertRaises(ValueError):
            restored.validate()

    def test_camera_calibration_detects_real_raster_boards(self) -> None:
        """Run board detection, view selection, fitting, and file output on perspective images."""
        rng = np.random.default_rng(12)
        frames = []
        for index in range(14):
            rvec = rng.uniform(-0.45, 0.45, 3)
            tvec = np.array(
                [rng.uniform(-0.14, -0.04), rng.uniform(-0.11, -0.02), rng.uniform(0.52, 0.78)]
            )
            image = render_checkerboard(self.camera, rvec, tvec)
            frames.append(Frame(image, f"synthetic_{index}.png", index, None, None))
        path = self.root / "fitted.npz"
        report = calibrate_camera(iter(frames), path, min_views=6, max_views=12)
        self.assertTrue(report["accepted"])
        fitted = CameraCalibration.load(path)
        np.testing.assert_allclose(np.diag(fitted.camera_matrix)[:2], [800, 820], atol=30)
        self.assertTrue(path.with_suffix(".json").is_file())
        self.assertTrue(self.root.joinpath("fitted_corners.jpg").is_file())

    def test_duplicate_boards_do_not_count_as_diverse_views(self) -> None:
        """Reject repeated frames instead of declaring a degenerate calibration successful."""
        image = render_checkerboard(
            self.camera, np.array([0.2, 0.1, 0.0]), np.array([-0.1, -0.07, 0.65])
        )
        frames = [Frame(image, "same.png", index, None, None) for index in range(4)]
        with self.assertRaisesRegex(ValueError, "distinct checkerboard views"):
            calibrate_camera(iter(frames), self.root / "bad.npz", min_views=3)
        self.assertFalse(self.root.joinpath("bad.npz").exists())

    def test_rejected_fit_preserves_previous_accepted_calibration(self) -> None:
        """Keep accepted data intact if a forced rerun fails its pixel-error limits."""
        rng = np.random.default_rng(5)
        frames = []
        for index in range(10):
            image = render_checkerboard(
                self.camera,
                rng.uniform(-0.45, 0.45, 3),
                np.array([rng.uniform(-0.14, -0.04), -0.06, rng.uniform(0.52, 0.78)]),
            )
            frames.append(Frame(image, "synthetic.png", index, None, None))
        output = self.root / "previous.npz"
        self.camera.save(output)
        before = output.read_bytes()
        with self.assertRaisesRegex(ValueError, "No new calibration saved"):
            calibrate_camera(iter(frames), output, min_views=6, max_rms_px=1e-6, force=True)
        self.assertEqual(output.read_bytes(), before)
        report = json.loads(self.root.joinpath("previous_rejected.json").read_text())
        self.assertFalse(report["accepted"])

    def test_metric_pose_and_marker_scale(self) -> None:
        """Recover the known pose and verify that a 100 mm edge controls metric depth."""
        rvec, tvec = marker_pose()
        pixels, _ = cv2.projectPoints(
            square_points(0.1), rvec, tvec, self.camera.camera_matrix, self.camera.distortion
        )
        result = estimate_pose(pixels, self.camera, 0.1)
        np.testing.assert_allclose(result.tvec, tvec, atol=1e-8)
        np.testing.assert_allclose(result.transform[:3, :3], cv2.Rodrigues(rvec)[0], atol=1e-8)
        doubled = estimate_pose(pixels, self.camera, 0.2)
        np.testing.assert_allclose(doubled.tvec, tvec * 2, atol=1e-8)

    def test_workspace_transform_and_camera_fingerprint(self) -> None:
        """Make the tabletop origin and normal consistent and reject another camera's transform."""
        image = render_marker(self.camera)
        path = self.root / "workspace.json"
        report, overlay = calibrate_workspace(image, self.camera, path, reference_height_m=0.005)
        transform = load_workspace(path, self.camera)
        corners = detect_markers(image, "DICT_4X4_50")[0]
        pose = estimate_pose(corners, self.camera, 0.1)
        np.testing.assert_allclose((transform @ pose.transform)[:3, 3], [0, 0, 0.005], atol=1e-9)
        self.assertGreater(transform[2, 3], 0)
        self.assertEqual(overlay.shape, image.shape)
        self.assertIsNone(report["T_simulation_table"])
        other = synthetic_camera()
        other.camera_matrix[0, 0] += 10
        with self.assertRaisesRegex(ValueError, "different camera"):
            load_workspace(path, other)

    def test_exact_front_facing_marker_pose(self) -> None:
        """Handle IPPE's frontal-square singularity without accepting a reversed surface normal."""
        rvec = np.array([np.pi, 0.0, 0.0])
        tvec = np.array([0.0, 0.0, 0.7])
        pixels, _ = cv2.projectPoints(
            square_points(0.1), rvec, tvec, self.camera.camera_matrix, self.camera.distortion
        )
        pose = estimate_pose(pixels, self.camera, 0.1)
        self.assertLess(pose.rms_px, 1e-5)
        np.testing.assert_allclose(pose.tvec, tvec, atol=1e-7)
        np.testing.assert_allclose(pose.transform[:3, 2], [0, 0, -1], atol=1e-6)

    def test_video_preserves_irregular_timestamps_and_frame_extraction(self) -> None:
        """Keep real PTS gaps and extract the requested frame rather than assuming nominal FPS."""
        images = [np.full((48, 64, 3), value, np.uint8) for value in (0, 80, 160)]
        video = self.root / "irregular.mkv"
        write_video(video, images, [0, 40, 160])
        frames = list(video_frames(video))
        np.testing.assert_allclose([frame.time_s for frame in frames], [0, 0.04, 0.16])
        sampled = list(video_frames(video, 0.1))
        self.assertEqual([frame.index for frame in sampled], [0, 2])
        output = self.root / "frame.png"
        extract_frame(video, 0.1, output, False)
        self.assertAlmostEqual(float(read_image(output).mean()), 160)
        with self.assertRaisesRegex(ValueError, "ends before"):
            extract_frame(video, 3, self.root / "missing.png", False)

    def test_validation_tracks_stationary_marker_and_height(self) -> None:
        """Complete table calibration and a measured height check from an actual encoded clip."""
        image = render_marker(self.camera)
        workspace = self.root / "workspace.json"
        calibrate_workspace(image, self.camera, workspace)
        video = self.root / "stationary.mkv"
        write_video(video, [image] * 6)
        report = validate_marker_video(
            video,
            self.camera,
            self.root / "check",
            workspace,
            expected_height=0,
            sample_seconds=0.04,
        )
        self.assertTrue(report["spatial_accuracy_passed"])
        self.assertLess(report["statistics"]["height_rmse_m"], 0.001)
        self.assertTrue(self.root.joinpath("check/marker-overlay.jpg").is_file())
        with self.root.joinpath("check/poses.csv").open() as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 6)

    def test_validation_records_occlusion_and_fails_bad_coverage(self) -> None:
        """Retain a missing detection in CSV and prevent gaps from passing feasibility checks."""
        image = render_marker(self.camera)
        blank = np.full_like(image, 255)
        video = self.root / "occluded.mkv"
        write_video(video, [image, blank, image])
        report = validate_marker_video(video, self.camera, self.root / "gaps", sample_seconds=0.04)
        self.assertFalse(report["stability_passed"])
        self.assertEqual(report["status_counts"]["missing"], 1)
        self.assertIsNone(report["spatial_accuracy_passed"])

    def test_stable_biased_height_fails_accuracy_and_cli(self) -> None:
        """Reject a stable but inaccurate height and return a failing command exit status."""
        image = render_marker(self.camera)
        workspace = self.root / "table.json"
        calibrate_workspace(image, self.camera, workspace)
        camera = self.root / "camera.npz"
        self.camera.save(camera)
        video = self.root / "bias.mkv"
        write_video(video, [image] * 5)
        output = self.root / "bias"
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "vizmanip",
                "calibration",
                "validate",
                "--video",
                str(video),
                "--camera",
                str(camera),
                "--workspace",
                str(workspace),
                "--expected-height-mm",
                "50",
                "--output",
                str(output),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(output.joinpath("report.json").read_text())
        self.assertTrue(report["stability_passed"])
        self.assertFalse(report["spatial_accuracy_passed"])
        self.assertFalse(report["passed"])

    def test_validation_reports_no_marker_without_fabricated_statistics(self) -> None:
        """Write a failed report even when the recording contains no detectable marker."""
        blank = np.full((720, 960, 3), 255, dtype=np.uint8)
        video = self.root / "blank.mkv"
        write_video(video, [blank] * 3)
        report = validate_marker_video(video, self.camera, self.root / "blank", sample_seconds=0.04)
        self.assertFalse(report["stability_passed"])
        self.assertIsNone(report["statistics"])
        self.assertFalse(self.root.joinpath("blank/marker-overlay.jpg").exists())

    def test_spatial_error_and_jitter_are_different_measurements(self) -> None:
        """Distinguish stable bias from random jitter and preserve signed height error."""
        positions = np.array([[0.0, 0.0, 0.11], [0.0, 0.0, 0.11]])
        report = stationary_statistics(positions, expected_height=0.1)
        self.assertAlmostEqual(report["height_error_m"], 0.01)
        self.assertEqual(report["jitter_rms_m"], 0)
        with self.assertRaises(ValueError):
            stationary_statistics(np.array([[0.0, 0.0, np.nan], [0, 0, 0]]))

    def test_height_check_requires_table_and_resolution_must_match(self) -> None:
        """Fail invalid physical-frame and image-size assumptions before producing results."""
        with self.assertRaisesRegex(ValueError, "requires --workspace"):
            validate_marker_video(
                self.root / "unused.mkv", self.camera, self.root / "bad", expected_height=0.1
            )
        with self.assertRaisesRegex(ValueError, "differs from calibration"):
            require_image_size(np.zeros((20, 30, 3), dtype=np.uint8), self.camera.image_size)

    def test_print_targets_and_overwrite_protection(self) -> None:
        """Produce dimensioned PDFs and preserve existing output files."""
        board = self.root / "checkerboard.pdf"
        report = generate_target(board, "checkerboard")
        self.assertEqual(report["pattern_mm"], [250, 175])
        self.assertTrue(board.read_bytes().startswith(b"%PDF"))
        with self.assertRaises(FileExistsError):
            generate_target(board, "checkerboard")
        marker = self.root / "marker.pdf"
        generate_target(marker, "marker")
        self.assertEqual(
            json.loads(marker.with_suffix(".json").read_text())["black_square_edge_mm"], 100
        )
        with self.assertRaisesRegex(ValueError, "does not fit"):
            generate_target(self.root / "huge.pdf", "checkerboard", square_mm=100)

    def test_marker_configuration_and_cli_errors(self) -> None:
        """Use the confirmed 100 mm default and return concise failures for invalid CLI input."""
        parser = build_parser()
        args = parser.parse_args(["calibration", "detect", "--image", "unused.png"])
        self.assertEqual(tracking_defaults(args), ("DICT_4X4_50", 0, 0.1))
        args = parser.parse_args(
            [
                "calibration",
                "detect",
                "--image",
                "unused.png",
                "--marker-mm",
                "80",
                "--marker-id",
                "2",
            ]
        )
        self.assertEqual(tracking_defaults(args), ("DICT_4X4_50", 2, 0.08))
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "vizmanip",
                "calibration",
                "detect",
                "--image",
                str(self.root / "absent.png"),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Calibration error:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_every_function_has_a_brief_explanation(self) -> None:
        """Enforce the requested explanatory docstrings on all project and test functions."""
        repository = Path(__file__).resolve().parents[1]
        for root in (repository / "src", repository / "tests"):
            for path in root.rglob("*.py"):
                for node in ast.walk(ast.parse(path.read_text())):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.assertTrue(
                            ast.get_docstring(node), f"Missing explanation: {path}:{node.lineno}"
                        )
