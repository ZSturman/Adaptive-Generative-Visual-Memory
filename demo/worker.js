// Runs the real agvm Python package off the main thread. Pictures stay here.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

const SETUP = `
import io, json
import numpy as np
from PIL import Image
from agvm import encode_image
from agvm.images import load_image_rgb
from agvm.io import dumps
from agvm.memory import Memory
import states

def rgba(a):
    return np.dstack([a, np.full(a.shape[:2], 255, np.uint8)]).tobytes()

def run(request, data, progress):
    request = json.loads(request)
    im = Image.fromarray(load_image_rgb(Image.open(io.BytesIO(bytes(data)))))
    im.thumbnail((640, 640), Image.LANCZOS)
    rgb = np.asarray(im)
    if "memory" in request:
        memory = Memory.from_dict(json.loads(request["memory"]))
        if "op" in request:
            memory = states.edit(memory, request["op"])
    else:
        memory = encode_image(rgb, detail=request["detail"], progress=lambda a, b: progress("shapes", a, b))
    info, frames = states.describe(memory, rgb, lambda a, b: progress("forgetting", a, b), request["style"])
    return json.dumps(info), rgba(rgb), [rgba(f) for f in frames], dumps(memory)
`;

let ready;
async function boot(wheel) {
  postMessage({ type: "progress", stage: "loading" });
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["numpy", "pillow"]);
  const [pkg, helper] = await Promise.all([wheel, "states.py"].map(async f => {
    const r = await fetch(f);
    if (!r.ok) throw new Error("Could not load " + f);
    return r.arrayBuffer();
  }));
  py.unpackArchive(pkg, "wheel");
  py.FS.writeFile("states.py", new Uint8Array(helper));
  py.runPython(SETUP);
  return py;
}

onmessage = async ({ data }) => {
  try {
    ready = ready || boot(data.wheel).catch(err => { ready = undefined; throw err; });
    const py = await ready;
    const run = py.globals.get("run");
    const result = run(JSON.stringify(data.request), new Uint8Array(data.bytes),
      (stage, done, total) => postMessage({ type: "progress", stage, done, total }));
    const [info, source, frames, memory] = result.toJs();
    result.destroy(); run.destroy();
    postMessage({ type: "done", id: data.id, info: JSON.parse(info), source, frames, memory });
  } catch (err) {
    let message = String(err.message || err).trim().split("\n").pop().replace(/^[\w.]*(Error|Exception): /, "");
    if (/cannot identify image/.test(message)) message = "This picture format could not be read. Try PNG, JPEG or WebP.";
    postMessage({ type: "error", id: data.id, message });
  }
};
