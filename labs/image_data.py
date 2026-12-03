"""Convert PNG/RGBA to the course .data format and display lab 3 class labels."""

import argparse
import struct
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("encode", "rgb", "rgba", "classes"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.mode == "encode":
        with Image.open(args.source) as im, args.destination.open("wb") as stream:
            stream.write(struct.pack("<ii", *im.size))
            stream.write(im.convert("RGBA").tobytes())
        return
    with args.source.open("rb") as stream:
        width, height = struct.unpack("<ii", stream.read(8))
        if width <= 0 or height <= 0:
            raise ValueError("invalid dimensions")
        data = stream.read()
        if len(data) != width * height * 4:
            raise ValueError("incorrect image length")
        im = Image.frombytes("RGBA", (width, height), data)
    if args.mode == "rgb":
        im = im.convert("RGB")
    elif args.mode == "classes":
        labels = im.getchannel("A")
        # Distinguishable colours for the first classes, then a cyclic RGB palette.
        colours = [(29, 100, 145), (231, 138, 50), (74, 160, 113)]
        colours.extend(((83 * i) % 256, (151 * i) % 256, (211 * i) % 256) for i in range(3, 256))
        im = Image.frombytes("P", labels.size, labels.tobytes())
        im.putpalette([component for rgb in colours for component in rgb])
    im.save(args.destination)


if __name__ == "__main__":
    main()
