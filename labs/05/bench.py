"""Benchmark representative random inputs and the largest permitted sorted input."""
import argparse
from array import array
import csv
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys

from verify import encode, sample

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--max", action="store_true")
parser.add_argument("--repeats", type=int, default=3)
args = parser.parse_args()
here = Path(__file__).resolve().parent
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["n", "family", "device", "blocks", "threads", "repeats", "median_ms"])
for n in ([16000000] if args.max else [10, 32768, 131073]):
    data = struct.pack("<i", n) + array("i", range(n)).tobytes() if args.max else encode(sample(n))
    configs = [(128,256)] if args.max else [(1,32),(16,64),(128,256),(256,512),(1024,1024)]
    for device, blocks, threads in [("cpu",1,32)] + [("gpu",b,t) for b,t in configs]:
        times = []
        for _ in range(args.repeats):
            r = subprocess.run([here / "build" / device, "--time", str(blocks), str(threads)],
                               input=data, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               check=True, env={**os.environ,"CUDA_MODULE_LOADING":"EAGER"})
            if not r.stderr.strip().endswith(b" ms"):
                sys.exit(r.stderr.decode())
            times.append(float(r.stderr.split()[0]))
        writer.writerow([n, "ascending" if args.max else "random", device, blocks, threads,
                         len(times), statistics.median(times)])
        sys.stdout.flush()
