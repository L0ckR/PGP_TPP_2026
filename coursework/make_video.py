"""Render video-scene.txt and encode a 60 fps H.264 MP4. TMPDIR holds the raw frames."""

import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
HEADER = struct.Struct("<ii")


def frame_size(frames, width, height):
    if frames < 1 or min(width, height) < 2 or width % 2 or height % 2:
        raise ValueError("yuv420p requires a positive frame count and even frame dimensions")
    return HEADER.size + width * height * 4


def encode_frames(raw, frames, width, height, output, ffmpeg):
    """Encode existing frame_N.data files in order, preserving them for retries."""
    raw, output = Path(raw), Path(output)
    frame_bytes = frame_size(frames, width, height)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".orbit-", dir=output.parent) as stage:
        movie = Path(stage) / "encoded.mp4"
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pixel_format", "rgba", "-video_size", f"{width}x{height}",
            "-framerate", "60", "-i", "pipe:0", "-an",
            "-vf", "scale=in_range=full:out_range=limited:out_color_matrix=bt709,"
                   "setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(movie),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for index in range(frames):
                path = raw / f"frame_{index}.data"
                with path.open("rb") as frame:
                    if os.fstat(frame.fileno()).st_size != frame_bytes:
                        raise ValueError(f"{path.name}: expected {frame_bytes} bytes")
                    if frame.read(HEADER.size) != HEADER.pack(width, height):
                        raise ValueError(f"{path.name}: unexpected RGBA dimensions")
                    shutil.copyfileobj(frame, encoder.stdin, length=1024 * 1024)
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise subprocess.CalledProcessError(encoder.returncode, command)
        movie.replace(output)


def make_video(renderer, output, ffmpeg):
    scene = (HERE / "video-scene.txt").read_text(encoding="utf-8").splitlines()
    frames = int(scene[0])
    width, height = map(int, scene[2].split()[:2])
    frame_bytes = frame_size(frames, width, height)
    with tempfile.TemporaryDirectory(prefix="orbit-frames-") as raw_dir:
        raw = Path(raw_dir)
        if shutil.disk_usage(raw).free < frames * frame_bytes:
            raise OSError(f"Set TMPDIR to a volume with at least {frames * frame_bytes:,} free bytes")
        # The renderer reads paths as whitespace-delimited tokens. Short local names
        # work even when the scene, staging directory or final output contains spaces.
        floor = scene[8].split()
        shutil.copyfile(HERE / Path(floor[12]).expanduser(), raw / "texture.data")
        floor[12] = "texture.data"
        scene[8] = " ".join(floor)
        scene[1] = "frame_%d.data"
        rendered = subprocess.run(
            [renderer, "--gpu"], cwd=raw, input="\n".join(scene) + "\n",
            text=True, stderr=subprocess.PIPE, check=True,
        )
        if rendered.stderr.strip():
            raise RuntimeError(rendered.stderr.strip())

        encode_frames(raw, frames, width, height, output, ffmpeg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path, help="path to the compiled CUDA renderer")
    parser.add_argument("output", nargs="?", type=Path, default=HERE / "media" / "orbit.mp4")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable (default: PATH)")
    args = parser.parse_args()
    exe = shutil.which(args.ffmpeg)
    if not exe:
        parser.error("ffmpeg was not found. Supply --ffmpeg /path/to/ffmpeg.")
    try:
        make_video(args.renderer.resolve(), args.output.resolve(), exe)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
