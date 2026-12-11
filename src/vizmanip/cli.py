"""Command-line tools for diagnostics and measured camera/workspace calibration."""

import argparse
import sys
import tomllib
from pathlib import Path


def marker_options(parser: argparse.ArgumentParser) -> None:
    """Add shared ArUco options whose defaults come from the project configuration."""
    parser.add_argument("--dictionary", help="ArUco dictionary (default: project config)")
    parser.add_argument("--marker-id", type=int, help="Printed ID (default: project config)")
    parser.add_argument(
        "--marker-mm", type=float, help="Outer black-square edge in mm (default: 100)"
    )


def build_parser() -> argparse.ArgumentParser:
    """Describe every command and its physical measurement requirements in CLI help."""
    parser = argparse.ArgumentParser(description="Video-guided manipulation development tools")
    parser.add_argument("--config", type=Path, default=Path("configs/project.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser(
        "doctor", help="check installed vision, video, and simulation tools"
    )
    doctor.add_argument("--render", type=Path, metavar="PNG", help="also verify OpenGL rendering")
    calibration = commands.add_parser(
        "calibration",
        help="print targets, calibrate the camera/table, and measure tracking errors",
        description="Keep the same phone lens, resolution, crop, focus, and zoom throughout. "
        "Intrinsics need varied checkerboard views; one marker image is insufficient.",
    )
    tasks = calibration.add_subparsers(dest="task", required=True)
    target = tasks.add_parser("target", help="generate a physical-size A4 PDF and metadata")
    target.add_argument("--kind", choices=["checkerboard", "marker"], default="checkerboard")
    target.add_argument("--columns", type=int, default=9, help="INNER corner columns (default: 9)")
    target.add_argument("--rows", type=int, default=6, help="INNER corner rows (default: 6)")
    target.add_argument(
        "--square-mm", type=float, default=25, help="Checker square edge (default: 25)"
    )
    marker_options(target)
    target.add_argument("--output", type=Path, default=Path("outputs/checkerboard.pdf"))
    target.add_argument("--force", action="store_true", help="replace existing outputs")

    camera = tasks.add_parser("camera", help="fit intrinsics from checkerboard photos or video")
    inputs = camera.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--video", type=Path, help="recording of the board in varied positions/tilts"
    )
    inputs.add_argument("--images", nargs="+", type=Path, help="image paths or directories")
    camera.add_argument("--columns", type=int, default=9, help="INNER corner columns (default: 9)")
    camera.add_argument("--rows", type=int, default=6, help="INNER corner rows (default: 6)")
    camera.add_argument("--square-mm", type=float, default=25, help="MEASURED printed square edge")
    camera.add_argument("--sample-seconds", type=float, default=0.5)
    camera.add_argument("--min-views", type=int, default=12)
    camera.add_argument("--max-views", type=int, default=60)
    camera.add_argument("--max-rms-px", type=float, default=2.0)
    camera.add_argument(
        "--output", type=Path, default=Path("data/calibration/camera_calibration.npz")
    )
    camera.add_argument("--force", action="store_true")

    frame = tasks.add_parser("frame", help="extract an unrotated reference frame from a video")
    frame.add_argument("--video", type=Path, required=True)
    frame.add_argument("--time", type=float, default=0, help="seconds from first decoded frame")
    frame.add_argument("--output", type=Path, default=Path("outputs/reference.png"))
    frame.add_argument("--force", action="store_true")

    detect = tasks.add_parser("detect", help="verify the existing marker's dictionary and ID")
    detect.add_argument("--image", type=Path, required=True)
    marker_options(detect)
    detect.add_argument("--output", type=Path, default=Path("outputs/marker-detected.jpg"))
    detect.add_argument("--force", action="store_true")

    workspace = tasks.add_parser(
        "workspace",
        help="establish the table frame from a flat, face-up marker",
        description="Place the marker flat on the table and capture a frame from the fixed camera. "
        "The same marker may then be attached to the book; do not move the camera.",
    )
    workspace.add_argument("--image", type=Path, required=True)
    workspace.add_argument(
        "--camera", type=Path, default=Path("data/calibration/camera_calibration.npz")
    )
    marker_options(workspace)
    workspace.add_argument(
        "--reference-height-mm",
        type=float,
        default=0,
        help="height of printed reference surface above table, including mount",
    )
    workspace.add_argument("--max-rms-px", type=float, default=2.0)
    workspace.add_argument(
        "--output", type=Path, default=Path("data/calibration/workspace_calibration.json")
    )
    workspace.add_argument("--force", action="store_true")

    validate = tasks.add_parser(
        "validate",
        help="measure error and jitter from a STATIONARY marker video",
        description="Measure the marker centre, including book thickness and mount height. "
        "Use several stationary clips at known heights before collecting demonstrations.",
    )
    validate.add_argument("--video", type=Path, required=True)
    validate.add_argument(
        "--camera", type=Path, default=Path("data/calibration/camera_calibration.npz")
    )
    validate.add_argument(
        "--workspace", type=Path, help="table calibration; required for height checks"
    )
    marker_options(validate)
    expected = validate.add_mutually_exclusive_group()
    expected.add_argument(
        "--expected-position-mm",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="measured marker centre in table frame, or camera frame without workspace",
    )
    expected.add_argument(
        "--expected-height-mm",
        type=float,
        help="measured marker centre above tabletop; requires --workspace",
    )
    validate.add_argument("--max-error-mm", type=float, default=10)
    validate.add_argument("--max-jitter-mm", type=float, default=5)
    validate.add_argument("--max-rms-px", type=float, default=2)
    validate.add_argument("--min-valid-fraction", type=float, default=0.9)
    validate.add_argument("--sample-seconds", type=float, default=0.1)
    validate.add_argument("--output", type=Path, default=Path("outputs/stationary-check"))
    validate.add_argument("--force", action="store_true")
    return parser


def tracking_defaults(args: argparse.Namespace) -> tuple[str, int, float]:
    """Resolve CLI overrides and configured marker dimensions, converting millimetres to metres."""
    settings = {}
    if args.config.exists():
        with args.config.open("rb") as handle:
            settings = tomllib.load(handle).get("tracking", {})
    dictionary = (
        args.dictionary
        if args.dictionary is not None
        else settings.get("dictionary", "DICT_4X4_50")
    )
    marker_id = (
        args.marker_id if args.marker_id is not None else settings.get("object_marker_id", 0)
    )
    marker_m = (
        args.marker_mm / 1000
        if args.marker_mm is not None
        else settings.get("marker_length_m", 0.1)
    )
    if not isinstance(dictionary, str) or not isinstance(marker_id, int):
        raise ValueError("Configured marker dictionary must be a string and marker ID an integer")
    from vizmanip.vision.common import positive
    from vizmanip.vision.targets import aruco_dictionary

    positive(marker_m, "Marker edge")
    if not 0 <= marker_id < len(aruco_dictionary(dictionary).bytesList):
        raise ValueError(f"Marker ID {marker_id} is outside dictionary {dictionary}")
    return dictionary, marker_id, marker_m


def extract_frame(video: Path, timestamp: float, output: Path, force: bool) -> None:
    """Save the first decoded frame at / after the requested relative video timestamp."""
    import math

    from vizmanip.vision.common import video_frames, write_image

    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("Frame time must be finite and nonnegative")
    frames = video_frames(video)
    try:
        for frame in frames:
            if frame.time_s + 1e-9 >= timestamp:
                write_image(output, frame.image, force)
                print(f"Saved frame {frame.index} at {frame.time_s:.3f} s to {output}")
                return
    finally:
        frames.close()
    raise ValueError(f"Video ends before requested time {timestamp:g} s")


def run_calibration(args: argparse.Namespace) -> int:
    """Dispatch calibration commands and print the locations and meaning of their results."""
    from vizmanip.vision.camera import CameraCalibration, calibrate_camera
    from vizmanip.vision.common import (
        check_outputs,
        image_frames,
        positive,
        read_image,
        video_frames,
        write_image,
    )
    from vizmanip.vision.markers import calibrate_workspace, detect_markers, marker_overlay
    from vizmanip.vision.targets import generate_target
    from vizmanip.vision.validation import validate_marker_video

    if args.task == "frame":
        extract_frame(args.video, args.time, args.output, args.force)
    elif args.task == "camera":
        positive(args.sample_seconds, "Sampling interval")
        frames = (
            video_frames(args.video, args.sample_seconds)
            if args.video is not None
            else image_frames(args.images)
        )
        report = calibrate_camera(
            frames,
            args.output,
            args.columns,
            args.rows,
            args.square_mm,
            args.min_views,
            args.max_views,
            args.max_rms_px,
            args.force,
        )
        print(f"Saved camera calibration to {args.output}")
        print(f"{report['view_count']} views; reprojection RMS {report['rms_px']:.3f} px.")
        print("Next: calibrate the table frame and validate measured marker heights.")
    else:
        dictionary, marker_id, marker_m = tracking_defaults(args)
        if args.task == "target":
            generate_target(
                args.output,
                args.kind,
                args.columns,
                args.rows,
                args.square_mm,
                marker_m * 1000,
                dictionary,
                marker_id,
                args.force,
            )
            print(f"Saved {args.kind} to {args.output}. Print at 100% and measure before use.")
        elif args.task == "detect":
            image = read_image(args.image)
            detections = detect_markers(image, dictionary)
            write_image(args.output, marker_overlay(image, detections), args.force)
            print(f"Detected {dictionary} IDs: {sorted(detections)}; overlay: {args.output}")
            if marker_id not in detections:
                raise ValueError(f"Expected marker ID {marker_id} was not detected")
        elif args.task == "workspace":
            overlay_path = args.output.with_name(args.output.stem + "_axes.jpg")
            check_outputs([args.output, overlay_path], args.force)
            report, overlay = calibrate_workspace(
                read_image(args.image),
                CameraCalibration.load(args.camera),
                args.output,
                dictionary,
                marker_id,
                marker_m,
                args.reference_height_mm / 1000,
                args.max_rms_px,
                args.force,
            )
            write_image(overlay_path, overlay, args.force)
            print(f"Saved table calibration to {args.output}; axes: {overlay_path}")
            print(report["table_axes"])
        elif args.task == "validate":
            import numpy as np

            report = validate_marker_video(
                args.video,
                CameraCalibration.load(args.camera),
                args.output,
                args.workspace,
                dictionary,
                marker_id,
                marker_m,
                np.asarray(args.expected_position_mm) / 1000 if args.expected_position_mm else None,
                args.expected_height_mm / 1000 if args.expected_height_mm is not None else None,
                args.max_error_mm / 1000,
                args.max_jitter_mm / 1000,
                args.max_rms_px,
                args.min_valid_fraction,
                args.sample_seconds,
                args.force,
            )
            print(f"Saved pose CSV, plot, and report in {args.output}")
            print(
                f"Valid samples: {report['valid_fraction']:.1%}; "
                f"stability passed: {report['stability_passed']}"
            )
            if report["statistics"] is not None:
                stats = report["statistics"]
                print(f"Stationary jitter RMS: {stats['jitter_rms_m'] * 1000:.2f} mm")
                if stats["height_error_m"] is not None:
                    print(f"Mean height error: {stats['height_error_m'] * 1000:.2f} mm")
            if report["spatial_accuracy_passed"] is None:
                print("Spatial accuracy was not checked: supply a measured position or height.")
            else:
                print(f"Spatial accuracy passed: {report['spatial_accuracy_passed']}")
            for failure in report["failures"]:
                print(f"FAIL {failure}")
            return int(not report["passed"])
    return 0


def main() -> int:
    """Parse CLI arguments and convert expected input/file errors into concise nonzero exits."""
    args = build_parser().parse_args()
    if args.command == "doctor":
        from vizmanip.diagnostics import run

        return run(args.render)
    import av
    import cv2

    try:
        return run_calibration(args)
    except (ValueError, OSError, KeyError, cv2.error, av.error.FFmpegError) as error:
        print(f"Calibration error: {error}", file=sys.stderr)
        return 2
