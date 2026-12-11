"""Generate dimensioned PDF calibration targets suitable for printing at 100%."""

from pathlib import Path

import cv2
import numpy as np
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure

from vizmanip.vision.common import check_outputs, positive, write_json


def aruco_dictionary(name: str) -> cv2.aruco.Dictionary:
    """Resolve only predefined ArUco dictionaries and give a readable name error."""
    if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise ValueError(f"Unknown ArUco dictionary: {name}")
    try:
        return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    except (cv2.error, TypeError) as error:
        raise ValueError(f"Unsupported ArUco dictionary: {name}") from error


def marker_image(dictionary_name: str, marker_id: int, pixels: int = 600) -> np.ndarray:
    """Create the encoded black square for a valid dictionary and marker ID."""
    dictionary = aruco_dictionary(dictionary_name)
    if not 0 <= marker_id < len(dictionary.bytesList):
        raise ValueError(f"Marker ID must be between 0 and {len(dictionary.bytesList) - 1}")
    return cv2.aruco.generateImageMarker(dictionary, marker_id, pixels)


def checkerboard_points(columns: int, rows: int, square_m: float) -> np.ndarray:
    """Return metric inner-corner coordinates in OpenCV row-major grid order."""
    positive(square_m, "Square edge")
    if columns < 3 or rows < 3:
        raise ValueError("Checkerboard requires at least 3 inner corners along each dimension")
    points = np.zeros((columns * rows, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * square_m
    return points


def generate_target(
    output: Path,
    kind: str,
    columns: int = 9,
    rows: int = 6,
    square_mm: float = 25.0,
    marker_mm: float = 100.0,
    dictionary: str = "DICT_4X4_50",
    marker_id: int = 0,
    force: bool = False,
) -> dict:
    """Write an A4 PDF and size metadata without scaling the pattern to fit the page."""
    if output.suffix.lower() != ".pdf":
        raise ValueError("Printable target output must have a .pdf extension")
    if kind == "checkerboard":
        checkerboard_points(columns, rows, square_mm / 1000)
        width, height = (columns + 1) * square_mm, (rows + 1) * square_mm
        image = (np.indices((rows + 1, columns + 1)).sum(axis=0) % 2 * 255).astype(np.uint8)
        metadata = {
            "kind": kind,
            "inner_columns": columns,
            "inner_rows": rows,
            "square_mm": square_mm,
        }
    elif kind == "marker":
        positive(marker_mm, "Marker edge")
        image = marker_image(dictionary, marker_id)
        width = height = marker_mm
        metadata = {
            "kind": kind,
            "dictionary": dictionary,
            "marker_id": marker_id,
            "black_square_edge_mm": marker_mm,
        }
    else:
        raise ValueError(f"Unknown target kind: {kind}")
    page_width, page_height = (297.0, 210.0) if width > height else (210.0, 297.0)
    if width > page_width - 30 or height > page_height - 35:
        raise ValueError("Target does not fit on A4 with print margins; choose smaller squares")
    sidecar = output.with_suffix(".json")
    check_outputs([output, sidecar], force)
    figure = Figure(figsize=(page_width / 25.4, page_height / 25.4))
    canvas = FigureCanvasPdf(figure)
    left, bottom = (page_width - width) / 2, (page_height - height) / 2
    axes = figure.add_axes(
        [left / page_width, bottom / page_height, width / page_width, height / page_height]
    )
    axes.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="auto")
    axes.set_axis_off()
    figure.text(0.5, 0.97, f"{kind}: {width:g} x {height:g} mm", ha="center", va="top")
    figure.text(
        0.5,
        0.035,
        "Print at 100% / actual size. Measure the print before use.",
        ha="center",
        fontsize=9,
    )
    with output.open("wb" if force else "xb") as handle:
        canvas.print_pdf(handle)
    metadata.update(
        {
            "page_mm": [page_width, page_height],
            "pattern_mm": [width, height],
            "print_scale": "100%; disable fit-to-page",
        }
    )
    write_json(sidecar, metadata, force)
    return metadata
