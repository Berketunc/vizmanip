"""Synthetic setup checks, independent of real recordings and robot assets."""

import io
import platform
from collections.abc import Callable
from functools import partial
from importlib.metadata import version
from pathlib import Path


def check_aruco() -> None:
    """Verify ArUco API."""
    import cv2
    import numpy as np

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 0, 160)
    image = np.pad(marker, 40, constant_values=255)
    _, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(image)
    if ids is None or ids.ravel().tolist() != [0]:
        raise RuntimeError("synthetic ArUco marker was not detected")


def check_transforms() -> None:
    """Verify a SciPy rotation and NumPy rigid-transform round trip."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", [0.1, 0.2, 0.3]).as_matrix()
    transform[:3, 3] = [0.2, -0.1, 0.4]
    point = np.array([0.1, 0.2, 0.3, 1.0])
    np.testing.assert_allclose(np.linalg.inv(transform) @ (transform @ point), point)


def check_video() -> None:
    """Verify video encoding and decoding preserve known presentation timestamps."""
    import av
    import numpy as np

    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width, stream.height = 64, 64
        stream.pix_fmt = "yuv420p"
        for index in range(3):
            frame = av.VideoFrame.from_ndarray(
                np.full((64, 64, 3), index * 80, dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    buffer.seek(0)
    with av.open(buffer) as container:
        timestamps = [frame.time for frame in container.decode(video=0)]
    if len(timestamps) != 3 or any(timestamp is None for timestamp in timestamps):
        raise RuntimeError("video decode did not preserve frame timestamps")
    np.testing.assert_allclose(timestamps, [0.0, 0.04, 0.08], atol=1e-6)


def check_plotting() -> None:
    """Verify that a 3D diagnostic plot can render without a desktop display."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(2, 2))
    canvas = FigureCanvasAgg(figure)
    figure.add_subplot(projection="3d").plot([0, 1], [0, 1], [0, 0.1])
    canvas.draw()


def check_physics(render: Path | None) -> None:
    """Verify MuJoCo contacts using a falling sphere and optionally save a rendered frame."""
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.002"/>
      <visual><global offwidth="320" offheight="240"/></visual>
      <worldbody>
        <light pos="0 0 2"/>
        <geom type="plane" size="1 1 0.1" rgba="0.2 0.2 0.2 1"/>
        <body pos="0 0 0.2">
          <freejoint/>
          <geom type="sphere" size="0.03" mass="0.1" rgba="1 0.4 0 1"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    data = mujoco.MjData(model)
    for _ in range(500):
        mujoco.mj_step(model, data)
    if not np.isfinite(data.qpos).all() or not 0.02 < data.qpos[2] < 0.04 or data.ncon < 1:
        raise RuntimeError("MuJoCo falling-body/contact check failed")
    if render is not None:
        import cv2

        render.parent.mkdir(parents=True, exist_ok=True)
        with mujoco.Renderer(model, height=240, width=320) as renderer:
            renderer.update_scene(data)
            pixels = renderer.render()
        if not cv2.imwrite(str(render), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"could not save render to {render}")
        print(f"     Render saved to {render}")


def run(render: Path | None = None) -> int:
    """Report installed versions and run independent checks, returning failure status."""
    print(f"Python {platform.python_version()} ({platform.system()})")
    failures = 0
    for package in (
        "numpy",
        "scipy",
        "opencv-contrib-python-headless",
        "av",
        "matplotlib",
        "mujoco",
    ):
        try:
            print(f"     {package} {version(package)}")
        except Exception as error:
            print(f"FAIL {package}: {error}")
            failures += 1
    checks: list[tuple[str, Callable[[], None]]] = [
        ("ArUco generation and detection", check_aruco),
        ("3D coordinate transforms", check_transforms),
        ("video encoding, decoding, and frame timestamps", check_video),
        ("headless 3D plotting", check_plotting),
        ("MuJoCo physics and contacts", partial(check_physics, render)),
    ]
    for label, check in checks:
        try:
            check()
            print(f"PASS {label}")
        except Exception as error:
            print(f"FAIL {label}: {error}")
            failures += 1
    print("Setup checks passed." if not failures else f"{failures} setup check(s) failed.")
    return int(failures > 0)
