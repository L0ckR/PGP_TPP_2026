"""Compare CUDA labels to rational arithmetic for ties and unequal training set sizes."""

import argparse
import random
import struct
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--large", action="store_true", help="include classes with 2^19 and 2^19-1 points")
    args = parser.parse_args()
    classes = [[[0], [1]], [[2], [2, 2, 2]], [[i % 20 for i in range(1 + j % 7)] for j in range(32)]]
    if args.large:
        classes.append([[0] * 524288, [1] * 524287])
    w, h = 5, 4
    rng = random.Random(741)
    pixels = bytearray(rng.randrange(256) for _ in range(4 * w * h))
    pixels[:12] = bytes((0, 0, 0, 7, 240, 240, 240, 6, 120, 120, 120, 5))
    header = struct.pack("<ii", w, h)
    with tempfile.TemporaryDirectory() as work:
        source, result = Path(work) / "input.data", Path(work) / "output.data"
        source.write_bytes(header + pixels)
        for groups in classes:
            means, lines = [], []
            for points in groups:
                means.append([Fraction(sum(pixels[4 * p + c] for p in points), len(points)) for c in range(3)])
                lines.append(str(len(points)) + " " + " ".join(f"{p % w} {p // w}" for p in points))
            control = "\n".join([str(source), str(result), str(len(groups)), *lines])
            run = subprocess.run([args.binary.resolve()], input=control, text=True, capture_output=True, check=True)
            assert not run.stdout and not run.stderr, run
            expected = bytearray(pixels)
            for i in range(w * h):
                distances = [sum((pixels[4 * i + c] - mean[c]) ** 2 for c in range(3)) for mean in means]
                expected[4 * i + 3] = distances.index(min(distances))
            assert result.read_bytes() == header + expected
    print("Проверки классификации пройдены")


if __name__ == "__main__":
    main()
