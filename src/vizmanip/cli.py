"""Small command-line entry point for repository setup checks."""

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Video-guided manipulation development tools")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser(
        "doctor", help="check installed vision, video, and simulation tools"
    )
    doctor.add_argument("--render", type=Path, metavar="PNG", help="also verify OpenGL rendering")
    args = parser.parse_args()
    if args.command == "doctor":
        from vizmanip.diagnostics import run

        return run(args.render)
    return 0
