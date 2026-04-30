"""Build a small Phase-3 demonstration memory with a shared sub-tree
and render both the image and its DAG diagram. Outputs:

* memories/demo_shared_blobs.json
* outputs/demo_shared_blobs.png       (256x256 render)
* outputs/demo_shared_blobs.dag.png   (DAG diagram with x3 badge)
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

from agvm.inspect import render_dag_diagram
from agvm.io import save_memory
from agvm.memory import Memory, Node
from agvm.primitives import BASE_COMPLEXITY
from agvm.render import render_memory


def build_demo() -> Memory:
    mem = Memory(root_id="root", nodes={})
    bg = Node(id="bg", type="constant_color",
              params={"rgb": [0.10, 0.12, 0.18]},
              complexity=BASE_COMPLEXITY["constant_color"])
    # Canonical blob at origin, unit-ish scale.
    blob = Node(id="blob_canon", type="gaussian_blob",
                params={"center": [0.0, 0.0],
                        "sigma_x": 0.18, "sigma_y": 0.18,
                        "color": [0.95, 0.55, 0.25]},
                complexity=BASE_COMPLEXITY["gaussian_blob"])
    # Three placement wrappers, each pointing at the same canonical node.
    wraps = []
    placements = [
        ("w_tl", (-0.45, -0.40), (0.9, 0.9)),
        ("w_br", (0.45, 0.40), (1.2, 1.2)),
        ("w_c", (0.0, 0.05), (0.6, 0.6)),
    ]
    for nid, (tx, ty), (sx, sy) in placements:
        w = Node(id=nid, type="composition",
                 children=["blob_canon"],
                 frame_transform={"translate": [tx, ty],
                                  "scale": [sx, sy], "rotate": 0.0},
                 complexity=BASE_COMPLEXITY["composition"])
        wraps.append(w)
    root = Node(id="root", type="composition",
                children=["bg"] + [w.id for w in wraps],
                complexity=BASE_COMPLEXITY["composition"])
    for n in (bg, blob, *wraps, root):
        mem.add(n)
    return mem


def main() -> None:
    mem = build_demo()
    assert mem.ref_count("blob_canon") == 3
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mem_path = os.path.join(here, "memories", "demo_shared_blobs.json")
    img_path = os.path.join(here, "outputs", "demo_shared_blobs.png")
    dag_path = os.path.join(here, "outputs", "demo_shared_blobs.dag.png")

    save_memory(mem, mem_path)

    img = render_memory(mem, size=(256, 256))
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(img_path)

    diagram = render_dag_diagram(mem)
    Image.fromarray(np.asarray(diagram, dtype=np.uint8)).save(dag_path)

    print(f"saved {mem_path}")
    print(f"saved {img_path} ({img.shape[1]}x{img.shape[0]})")
    print(f"saved {dag_path} ({diagram.shape[1]}x{diagram.shape[0]})")
    print(f"ref_count(blob_canon) = {mem.ref_count('blob_canon')}")
    print(f"total_complexity      = {mem.total_complexity()}")


if __name__ == "__main__":
    main()
