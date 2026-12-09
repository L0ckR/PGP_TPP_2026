"""Check both compiled programs through stdin and stdout."""
import argparse
from pathlib import Path
import subprocess


def check(binary, cases):
    for data, expected in cases:
        run = subprocess.run([binary.resolve()], input=data + "\n", text=True,
                             capture_output=True, check=True)
        if run.stderr or run.stdout != expected + "\n":
            raise SystemExit(f"{binary.name}: {data!r} gave {run.stdout!r} {run.stderr!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hw1", type=Path)
    parser.add_argument("hw2", type=Path)
    args = parser.parse_args()
    check(args.hw1, [
        ("2 3 1", "-0.500000 -1.000000"),
        ("1 2 1", "-1.000000"),
        ("1 2 3", "imaginary"),
        ("-1 0 4", "-2.000000 2.000000"),
        ("1 -0 -4", "2.000000 -2.000000"),
        ("0 2 -6", "3.000000"),
        ("0 0 0", "any"),
        ("0 0 1", "incorrect"),
        ("1 0 0", "0.000000"),
        ("1 -10000 1", "10000.000000 0.000100"),
        ("1e30 1e30 1e30", "imaginary"),
        ("1e-30 1e-30 1e-30", "imaginary"),
    ])
    check(args.hw2, [
        ("3\n3 -1 2", "-1.000000e+00 2.000000e+00 3.000000e+00"),
        ("5\n9 8 7 5 3", "3.000000e+00 5.000000e+00 7.000000e+00 8.000000e+00 9.000000e+00"),
        ("4\n-2.5 0 1.25 1.25", "-2.500000e+00 0.000000e+00 1.250000e+00 1.250000e+00"),
        ("1\n0.125", "1.250000e-01"),
        ("0", ""),
    ])
    print("Оба ДЗ прошли проверку")
