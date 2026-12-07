"""Reproduce measured performance figures, the scene diagrams and the animation.

Usage: python study.py {benchmark,figures,animation} /path/to/renderer
Run from the coursework directory. Dependencies for figures and animation:
matplotlib, numpy, Pillow, imageio-ffmpeg. The benchmark also invokes nvcc.
"""

import argparse
import csv
import itertools
import math
import os
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEDIA = HERE / "media"
SCENE = (HERE / "scene.txt").read_text().splitlines()


def run(renderer, mode, lines):
    p = subprocess.run(
        [renderer, mode],
        input="\n".join(lines) + "\n",
        text=True,
        cwd=HERE,
        capture_output=True,
        check=True,
    )
    if p.stderr:
        raise RuntimeError(p.stderr)
    return [
        (int(f), float(t), int(r))
        for f, t, r in (line.split("\t") for line in p.stdout.splitlines())
    ]


def test_scene(directory, case, value):
    lines = SCENE.copy()
    lines[0:3] = ["8", str(directory / "f%d.data"), "256 170 61"]
    # Fix camera and target so all repeats trace the same rays.
    lines[3:5] = ["6.8 2.4 -0.75 0 0 0 0 0 0 0", "0 0 0 0 0 0 0 0 0 0"]
    lines[-1] = "4 1"
    if case == "depth":
        lines[-1] = f"{value} 1"
    elif case == "view":
        radius, height, angle = [(6.8, 2.4, -0.75), (4.8, 1.15, 2.1), (6.1, 5, 0.3)][
            value
        ]
        lines[3] = f"{radius} {height} {angle} 0 0 0 0 0 0 0"
    elif case == "lamps":
        del lines[10 + value : 13]
        lines[9] = str(value)
    return lines


def benchmark(renderer):
    cases = (
        [("depth", i) for i in [0, 2, 4, 6]]
        + [("lamps", i) for i in [0, 1, 2, 3]]
        + [("view", i) for i in range(3)]
    )
    with (
        tempfile.TemporaryDirectory() as temp,
        (HERE / "benchmarks.csv").open("w", newline="") as f,
    ):
        directory = Path(temp)
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["factor", "value", "mode", "repeat", "ms", "rays"])
        for case, value in cases:
            for mode in ["cpu", "gpu"]:
                rows = run(renderer, "--" + mode, test_scene(directory, case, value))
                table.writerows((case, value, mode, *row) for row in rows[1:])
        for blocks, threads in [(64, 64), (128, 128), (256, 256), (128, 256)]:
            binary = directory / "configuration"
            args = ["/usr/bin/nvcc", "-O3", "-Werror", "cross-execution-space-call"]
            if os.environ.get("CUDAHOSTCXX"):
                args += ["-ccbin", os.environ["CUDAHOSTCXX"]]
            subprocess.run(
                [
                    *args,
                    f"-DBLOCK_COUNT={blocks}",
                    f"-DTHREADS_PER_BLOCK={threads}",
                    str(HERE / "tracing.cu"),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            rows = run(binary, "--gpu", test_scene(directory, "kernel", 0))
            table.writerows(
                ("kernel", f"{blocks}x{threads}", "gpu", *row) for row in rows[1:]
            )


def make_animation(renderer):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw

    lines = SCENE.copy()
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        lines[1] = str(folder / "f%d.data")
        rows = run(renderer, "--gpu", lines)
        with (MEDIA / "frame-times.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["frame", "ms", "rays"])
            writer.writerows(rows)
        width, height, _ = map(int, lines[2].split())
        frames = int(lines[0])
        sample = [round(i * frames / 10) % frames for i in range(10)]
        contact = Image.new("RGB", (width * 2, (height + 28) * 5), "#ffffff")
        draw = ImageDraw.Draw(contact)
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{width}x{height}",
            "-framerate",
            "24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(MEDIA / "orbit-study.mp4"),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i in range(frames):
                data = (folder / f"f{i}.data").read_bytes()
                assert struct.unpack_from("<ii", data) == (width, height)
                encoder.stdin.write(data[8:])
                if i in sample:
                    j = sample.index(i)
                    im = Image.frombytes("RGBA", (width, height), data[8:]).convert(
                        "RGB"
                    )
                    # Standalone full-sized images for inclusion in the formal report.
                    im.save(MEDIA / f"frame-{i:02}.png")
                    x = (j % 2) * width
                    y = (j // 2) * (height + 28)
                    contact.paste(im, (x, y))
                    draw.text(
                        (x + 8, y + height + 6),
                        f"{i:02} / {i * 360 / frames:.0f} deg",
                        fill="#24384c",
                    )
            encoder.stdin.close()
            assert encoder.wait() == 0
        contact.save(MEDIA / "frames.jpg", quality=92)


def polyhedron(kind, center, radius):
    import numpy as np

    verts = [] if kind == 2 else list(itertools.product([-1, 1], repeat=3))
    phi = (1 + math.sqrt(5)) / 2
    if kind:
        for a, b in itertools.product([-1, 1], repeat=2):
            u = a / phi if kind == 1 else a
            v = b * phi
            verts.extend([(0, u, v), (v, 0, u), (u, v, 0)])
    points = np.array(verts, dtype=float)
    points /= np.linalg.norm(points, axis=1)[:, None]
    ax = 0.21 if kind == 0 else 0.31 * (kind + 1)
    az = 0.28 * (kind + 1)

    def cs(a):
        return math.cos(a), math.sin(a)

    ca, sa = cs(ax)
    cb, sb = cs(az)
    points = (
        points
        @ np.array([[1, 0, 0], [0, ca, sa], [0, -sa, ca]])
        @ np.array([[cb, sb, 0], [-sb, cb, 0], [0, 0, 1]])
    )
    polygons = []
    for i, j, k in itertools.combinations(range(len(points)), 3):
        normal = np.cross(points[j] - points[i], points[k] - points[i])
        length = np.linalg.norm(normal)
        if length < 1e-6:
            continue
        normal /= length
        if normal @ points[i] < 0:
            normal = -normal
        delta = (points - points[i]) @ normal
        ids = np.where(abs(delta) < 1e-6)[0]
        if max(delta) > 1e-6 or (i, j, k) != tuple(ids[:3]):
            continue
        face = points[ids]
        centered = face - face.mean(axis=0)
        u = centered[0] / np.linalg.norm(centered[0])
        v = np.cross(normal, u)
        polygons.append(
            (
                face[np.argsort(np.arctan2(centered @ v, centered @ u))] * radius
                + center
            ).tolist()
        )
    assert len(polygons) == (6, 12, 20)[kind]
    return polygons


def figures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )

    def orbit(line):
        r, z, phi, ar, az, wr, wz, wphi, pr, pz = map(float, line.split())
        t = np.linspace(0, 2 * np.pi, 240)
        radial = r + ar * np.sin(wr * t + pr)
        return (
            radial * np.cos(phi + wphi * t),
            radial * np.sin(phi + wphi * t),
            z + az * np.sin(wz * t + pz),
        )

    fig = plt.figure(figsize=(11, 4.6), layout="constrained")
    for idx, angle in enumerate([(25, -65), (68, 36)]):
        ax = fig.add_subplot(1, 2, idx + 1, projection="3d")
        ax.view_init(*angle)
        for kind in range(3):
            p = list(map(float, SCENE[5 + kind].split()))
            polygons = polyhedron(kind, p[:3], p[6])
            ax.add_collection3d(
                Poly3DCollection(
                    polygons,
                    facecolors=[p[3:6]],
                    edgecolors="#273a48",
                    linewidths=0.5,
                    alpha=0.72,
                )
            )
        corners = np.array(SCENE[8].split()[:12], dtype=float).reshape(4, 3)
        ax.add_collection3d(
            Poly3DCollection(
                [corners[[0, 1, 2]], corners[[0, 2, 3]]],
                facecolors="#b5c5ce",
                edgecolors="#7a8a95",
                alpha=0.18,
            )
        )
        ax.plot(*orbit(SCENE[3]), color="#076aaa", label="Камера")
        ax.plot(
            *orbit(SCENE[4]), color="#bb3318", label="Точка наблюдения", linewidth=2
        )
        ax.set(
            xlim=(-8, 8),
            ylim=(-8, 8),
            zlim=(-1.5, 4),
            xlabel="x",
            ylabel="y",
            zlabel="z",
        )
        ax.set_box_aspect((1, 1, 0.48))
        ax.legend(loc="upper left", fontsize=8)
    fig.savefig(MEDIA / "geometry.png", dpi=150)
    plt.close(fig)
    with (HERE / "benchmarks.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    for ax, factor, labels, title in zip(
        axes.flat,
        ["depth", "lamps", "view", "kernel"],
        [
            ["0", "2", "4", "6"],
            ["0", "1", "2", "3"],
            ["0", "1", "2"],
            ["64x64", "128x128", "256x256", "128x256"],
        ],
        [
            "Глубина трассировки",
            "Верхние источники света",
            "Ракурс камеры",
            "Блоки × нити",
        ],
    ):
        for index, mode in enumerate(["cpu", "gpu"] if factor != "kernel" else ["gpu"]):
            vals = [
                statistics.median(
                    float(r["ms"])
                    for r in rows
                    if r["factor"] == factor and r["value"] == v and r["mode"] == mode
                )
                for v in labels
            ]
            x = np.arange(len(labels))
            if factor == "kernel":
                ax.bar(x, vals, width=0.55, color="#2972a1")
            else:
                ax.bar(
                    x + (index - 0.5) * 0.37,
                    vals,
                    width=0.37,
                    label=mode.upper(),
                    color=["#c37a43", "#2972a1"][index],
                )
                ax.set_yscale("log")
                ax.legend(fontsize=8)
        ticks = (
            [v.replace("x", " × ") for v in labels]
            if factor != "view"
            else ["Общий", "Ближний", "Сверху"]
        )
        ax.set_xticks(np.arange(len(labels)), ticks)
        ax.set(title=title, ylabel="Медиана, мс")
        ax.grid(axis="y", alpha=0.22)
    fig.savefig(MEDIA / "performance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["benchmark", "figures", "animation"])
    parser.add_argument("renderer", type=Path, nargs="?", default=HERE / "coursework")
    args = parser.parse_args()
    MEDIA.mkdir(exist_ok=True)
    if args.action == "benchmark":
        benchmark(args.renderer.resolve())
    elif args.action == "animation":
        make_animation(args.renderer.resolve())
    else:
        figures()
