"""Compare complete binary output with Python's independently sorted reference."""
from array import array
from pathlib import Path
import random
import struct
import sys
import subprocess

HERE = Path(__file__).resolve().parent
PROGRAMS = [HERE / "build" / p for p in ("cpu", "gpu")]
INT_MIN, INT_MAX = -(2**31), 2**31 - 1


def encode(values):
    return struct.pack("<i", len(values)) + array("i", values).tobytes()


def sample(n):
    rng = random.Random(n)
    return [rng.randint(INT_MIN, INT_MAX) for _ in range(n)]


if __name__ == "__main__":
    if sys.argv[1:] == ["--max"]:
        n = 16_000_000
        # Rotate the endpoints between neighboring tiles to exercise merges at full size.
        values = array("i", range(n))
        expected = values.tobytes()
        for boundary in range(1024, n, 1024):
            values[boundary - 1], values[boundary] = values[boundary], values[boundary - 1]
        data = struct.pack("<i", n) + values.tobytes()
        for program in PROGRAMS:
            result = subprocess.run([program], input=data, capture_output=True, check=True)
            assert not result.stderr and result.stdout == expected
            print(f"{program.name}: {n} integers checked byte for byte")
        sys.exit(0)
    cases = [[], [INT_MIN], [0, 9, 8, 7, 6, 5, 4, 3, 2, 1],
             [INT_MIN, INT_MAX, 0, INT_MIN, 1, INT_MAX] * 400,
             [INT_MAX] * 2049, list(range(8193, 0, -1)), list(range(4097))]
    cases += [sample(n) for n in (31, 1023, 1024, 1025, 2047, 2048, 2050, 7171, 17077)]
    for program in PROGRAMS:
        for values in cases:
            result = subprocess.run([program], input=encode(values), capture_output=True, check=True)
            assert not result.stderr, result.stderr
            assert result.stdout == array("i", sorted(values)).tobytes(), (program, len(values))
        for data in (b"", struct.pack("<i", -1), struct.pack("<i", 16000001), struct.pack("<ii", 2, 1)):
            result = subprocess.run([program], input=data, capture_output=True, check=True)
            assert not result.stdout and result.stderr.startswith(b"ERROR:"), result
        print(f"{program.name}: {len(cases)} sorted arrays, 4 malformed inputs")
