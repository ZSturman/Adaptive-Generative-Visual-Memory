// Runs the real agvm Python package off the main thread. Pictures stay here.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

const SETUP = `
import io, json
import numpy as np
from PIL import Image
from agvm import encode_image, decay_series, render_memory
from agvm.animation import fitted_size
from agvm.compare import psnr
from agvm.images import load_image_rgb
from agvm.io import dumps

def run(data, detail, importance, steps, progress):
    img = Image.open(io.BytesIO(bytes(data)))
    rgb = load_image_rgb(img)
    im = Image.fromarray(rgb)
    im.thumbnail((640, 640), Image.LANCZOS)
    rgb = np.asarray(im)
    h, w = rgb.shape[:2]
    memory = encode_image(rgb, detail=detail, progress=lambda a, b: progress("shapes", a, b))
    progress("forgetting", 0, steps)
    strengths = [i / (steps - 1) for i in range(steps)]
    out, last, frame = [], None, -1
    frames = []
    for i, m in enumerate(decay_series(memory, strengths, importance=importance)):
        key = (m.metrics["decay_mse"], m.metrics["complexity_total"])
        if key != last:
            pic = render_memory(m, (w, h))
            frames.append(np.dstack([pic, np.full((h, w), 255, np.uint8)]).tobytes())
            frame, last = frame + 1, key
        out.append({"strength": strengths[i], "frame": frame, "parts": len(m.nodes),
                    "complexity": m.total_complexity(), "psnr": round(min(99.0, psnr(rgb, pic)), 1)})
        progress("forgetting", i + 1, steps)
    source = np.dstack([rgb, np.full((h, w), 255, np.uint8)]).tobytes()
    return json.dumps({"w": w, "h": h, "states": out}), source, frames, dumps(memory)
`;

let ready;
async function boot(wheel) {
  postMessage({ type: "progress", stage: "loading" });
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["numpy", "pillow"]);
  const wheelBytes = await (await fetch(wheel)).arrayBuffer();
  py.unpackArchive(wheelBytes, "wheel");
  py.runPython(SETUP);
  return py;
}

onmessage = async ({ data }) => {
  try {
    ready = ready || boot(data.wheel).catch(err => { ready = undefined; throw err; });
    const py = await ready;
    const run = py.globals.get("run");
    const result = run(new Uint8Array(data.bytes), data.detail, data.importance, data.steps,
      (stage, done, total) => postMessage({ type: "progress", stage, done, total }));
    const [info, source, frames, memory] = result.toJs();
    result.destroy(); run.destroy();
    postMessage({ type: "done", id: data.id, info: JSON.parse(info), source, frames, memory });
  } catch (err) {
    const lines = String(err.message || err).trim().split("\n");
    if (/UnidentifiedImageError/.test(lines.at(-1))) lines.push("This picture format could not be read. Try PNG, JPEG or WebP.");
    postMessage({ type: "error", id: data.id, message: lines.at(-1) });
  }
};
