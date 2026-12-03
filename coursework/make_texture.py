"""Generate the 256 × 256 ceramic mosaic used by the default scene."""

import math
import struct
from pathlib import Path

side = 256
pixels = bytearray()
for y in range(side):
    for x in range(side):
        i, j = x // 24, y // 16
        edge = min(
            (x + (j % 2) * 12) % 24, y % 16, 23 - (x + (j % 2) * 12) % 24, 15 - y % 16
        )
        tone = ((i * 13 + j * 7) % 9) / 9
        grain = 3 * math.sin(x * 0.3 + math.sin(y * 0.2))
        rgb = (
            (12, 19, 26)
            if edge == 0
            else (20 + 8 * tone, 31 + 14 * tone, 39 + 13 * tone)
        )
        pixels.extend((*[int(c + grain) for c in rgb], 255))
Path(__file__).with_name("floor.data").write_bytes(
    struct.pack("<ii", side, side) + pixels
)
