"""Encode a picture, forget most of it, and compare.

    python examples/quickstart.py [IMAGE]
"""

import os
import sys

from PIL import Image

from agvm import (add_interpretation, decay_series, encode_image, load_memory, render_memory,
                  save_memory)

path = sys.argv[1] if len(sys.argv) > 1 else "docs/images/source/coffee.jpg"
os.makedirs("outputs", exist_ok=True)

memory = encode_image(path, detail="medium")
print(f"{len(memory.nodes)} parts, {memory.metrics['psnr']:.1f} dB")

# A memory is plain data. The last shape placed is the last child of the root.
shape = memory.nodes[memory.nodes[memory.root_id].children[-1]]
print("one part:", shape.type, shape.params)

# Naming something protects its evidence, and the name outlives the picture.
add_interpretation(memory, memory.root_id, "the thing I noticed", [shape.id])
save_memory(memory, "outputs/quickstart.json")

memory = load_memory("outputs/quickstart.json")
size = tuple(memory.metrics["source_size"])
for strength, faded in zip((0, 0.5, 0.8, 1), decay_series(memory, [0, 0.5, 0.8, 1])):
    name = f"outputs/quickstart.{int(strength * 100)}.png"
    Image.fromarray(render_memory(faded, size)).save(name)
    print(f"strength {strength}: {len(faded.nodes)} parts -> {name}")
