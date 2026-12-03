"""Check arbitrary reduction factors, partial tiles and 64-bit colour sums."""

import argparse
import random
import struct
import subprocess
import tempfile
from pathlib import Path


def check(executable, directory, w, h, sx, sy, pixels, expected):
    source, result = directory / "input.data", directory / "output.data"
    source.write_bytes(struct.pack("<ii", w, h) + pixels)
    width, height = w // sx, h // sy
    run = subprocess.run([executable], input=f"{source}\n{result}\n{width} {height}\n",
                         text=True, capture_output=True, check=True)
    assert not run.stderr and not run.stdout, run
    assert result.read_bytes() == struct.pack("<ii", width, height) + expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--large", action="store_true", help="include an 80 MB overflow fixture")
    args = parser.parse_args()
    rng = random.Random(741)
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        for w, h, sx, sy in [(6, 4, 3, 2), (1, 3, 1, 1), (24, 4, 3, 1), (202, 153, 101, 51)]:
            pixels = bytes(rng.randrange(256) for _ in range(4 * w * h))
            expected = bytearray()
            for y in range(0, h, sy):
                for x in range(0, w, sx):
                    offsets = [4 * (yy * w + xx) for yy in range(y, y + sy) for xx in range(x, x + sx)]
                    expected.extend(sum(pixels[i + c] for i in offsets) // len(offsets) for c in range(3))
                    expected.append(0)
            check(args.binary.resolve(), directory, w, h, sx, sy, pixels, expected)
        if args.large:
            w, h = 5000, 4000
            pixels = bytes((255, 250, 245, 17)) * (w * h)
            check(args.binary.resolve(), directory, w, h, w, h, pixels, bytes((255, 250, 245, 0)))
    print("Проверки SSAA пройдены")


if __name__ == "__main__":
    main()
