"""Write one CSV row per median. Pass --max for a separate boundary-size run."""
import argparse
import csv
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from verify import encode, matrix_of_size

parser = argparse.ArgumentParser(description=__doc__)
sizes = parser.add_mutually_exclusive_group()
sizes.add_argument("--max", action="store_true")
sizes.add_argument("--large", action="store_true", help="single configuration at dense n=1024")
parser.add_argument("--repeats", type=int, default=3)
args = parser.parse_args()
here = Path(__file__).resolve().parent
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["n", "family", "device", "blocks", "threads", "repeats", "median_ms"])
with tempfile.TemporaryFile() as inp:
    for n in ([10000] if args.max else [1024] if args.large else [8, 64, 256]):
        inp.seek(0)
        inp.truncate()
        if args.max:
            inp.write(f"{n}\n".encode())
            # Diagonal entries vary; the normal program reads the full dense representation.
            for i in range(n):
                inp.write(b"0 " * i + str(i % 7 + 1).encode() + b" " + b"0 " * (n - i - 1) + b"\n")
        else:
            inp.write(encode(matrix_of_size(n)))
        configs = [(1,32),(16,64),(128,128),(256,256),(1024,1024)]
        if args.max:
            configs = [(128,128)]
        elif args.large:
            configs = [(256,256)]
        for device, blocks, threads in [("cpu",1,32)] + [("gpu",b,t) for b,t in configs]:
            times = []
            for _ in range(args.repeats):
                inp.seek(0)
                command = [str(here / "build" / device), "--time", str(blocks), str(threads)]
                r = subprocess.run(command, stdin=inp, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE, check=True, env={**os.environ,"CUDA_MODULE_LOADING":"EAGER"})
                if not r.stderr.strip().endswith(b" ms"):
                    sys.exit(r.stderr.decode())
                times.append(float(r.stderr.split()[0]))
            writer.writerow([n, "diagonal" if args.max else "dense", device, blocks, threads,
                             len(times), statistics.median(times)])
            sys.stdout.flush()
