"""Exercise the checker interface and compare independent CPU/GPU executions."""

import argparse
import os
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("renderer", type=Path, nargs="?", default=HERE / "coursework")
args = parser.parse_args()
renderer = args.renderer.resolve()


def call(flags, data="", env=None):
    p = subprocess.run(
        [renderer, *flags],
        input=data,
        text=True,
        capture_output=True,
        check=True,
        cwd=HERE,
        env=env,
    )
    return p.stdout, p.stderr


scene = call(["--default"])[0]
assert scene == (HERE / "scene.txt").read_text()
assert call(["--gpu"], "invalid\n")[1].startswith("ERROR: ")
with tempfile.TemporaryDirectory() as work:
    for case in ("default", "no_lights", "tilted_floor"):
        lines = scene.splitlines()
        lines[:3] = ["2", f"{work}/frame_%d.data", "96 62 61"]
        if case == "no_lights":
            lines[9] = "0"
            del lines[10:13]
            lines[-1] = "0 1"
            for i in [5, 6, 7]:
                values = lines[i].split()
                values[-1] = "0"
                lines[i] = " ".join(values)
        elif case == "tilted_floor":
            # Rotate the floor normal and test both triangle-to-UV mappings.
            values = lines[8].split()
            values[2] = values[5] = "-2.2"
            lines[8] = " ".join(values)
        images = []
        counts = []
        for flags in [["--cpu"], []]:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="") if flags else None
            output, error = call(flags, "\n".join(lines) + "\n", env=env)
            assert not error, error
            stats = [line.split("\t") for line in output.splitlines()]
            assert [int(r[0]) for r in stats] == [0, 1]
            counts.append(sum(int(r[2]) for r in stats))
            frames = []
            for j in range(2):
                data = Path(work, f"frame_{j}.data").read_bytes()
                assert (
                    struct.unpack_from("<ii", data) == (96, 62)
                    and len(data) == 8 + 96 * 62 * 4
                )
                assert set(data[11::4]) == {255}
                frames.extend(data[8:])
            images.append(frames)
        differences = [abs(a - b) for a, b in zip(*images)]
        mean = sum(differences) / len(differences)
        # Single-precision FMA may shift a ray on a facet/LED boundary.
        assert mean < 0.25 and abs(counts[0] - counts[1]) <= max(counts) * 0.002, (
            case,
            mean,
            counts,
        )
        print(
            f"{case}: CPU/GPU rays {counts[0]}/{counts[1]}, mean RGBA error {mean:.5f}/255, max {max(differences)}"
        )
