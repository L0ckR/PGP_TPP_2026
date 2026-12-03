"""Check both executables through their ordinary text interfaces."""
import math
from pathlib import Path
import random
import subprocess

HERE = Path(__file__).resolve().parent
PROGRAMS = [HERE / "build" / p for p in ("cpu", "gpu")]


def encode(matrix):
    rows = [" ".join(map(str, row)) for row in matrix]
    return (str(len(matrix)) + "\n" + "\n".join(rows) + "\n").encode()


def matrix_of_size(n):
    rng = random.Random(n)
    a = [[rng.randrange(-5, 6) for _ in range(n)] for _ in range(n)]
    for i, row in enumerate(a):
        row[i] = n * 6
    rng.shuffle(a)  # Permute the dominant diagonal to exercise row exchanges.
    return a


def residual(a, output):
    n = len(a)
    inverse = [list(map(float, s.split())) for s in output.splitlines()]
    assert len(inverse) == n and all(len(row) == n for row in inverse)
    return max(abs(math.fsum(a[i][k] * inverse[k][j] for k in range(n)) - (i == j))
               for i in range(n) for j in range(n))


if __name__ == "__main__":
    cases = [[[1]], [[1e-15, 0], [0, -2e-15]], [[1, 2], [3, 4]],
             [[0, 0, 1], [1, 0, 0], [0, -2, 1]], matrix_of_size(17), matrix_of_size(37)]
    for program in PROGRAMS:
        errors = []
        for matrix in cases:
            result = subprocess.run([program], input=encode(matrix), capture_output=True, check=True)
            assert not result.stderr, result.stderr
            errors.append(residual(matrix, result.stdout))
        assert max(errors) < 1e-10
        for data in (b"0", b"10001", b"2\n1 2\n", b"2\n1 2\n2 4\n", b"1\nnan"):
            result = subprocess.run([program], input=data, capture_output=True, check=True)
            assert not result.stdout and result.stderr.startswith(b"ERROR:"), result
        print(f"{program.name}: {len(cases)} inverses, 5 errors, max absolute residual {max(errors):.3g}")
