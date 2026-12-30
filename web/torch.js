import { loadPyodide } from "./runtime/pyodide.mjs";
import { connect } from "./gpu.js";
import { vdot } from "./vdot.js";

// Call once per worker. The core runtime has no MR2, plotting or demo data dependency.
export async function loadTorch({
  mode = "native",
  stdout,
  stderr,
  lab = false,
} = {}) {
  if (!["native", "cpu"].includes(mode))
    throw Error("Expected native or cpu mode");
  const runtime = new URL("./runtime/", import.meta.url);
  const py = await loadPyodide({ indexURL: runtime.href, stdout, stderr });
  await py.loadPackage([
    "libopenblas",
    "numpy",
    "sympy",
    "networkx",
    "fsspec",
    "jinja2",
    "typing-extensions",
    ...(lab
      ? ["requests", "setuptools", "matplotlib", "h5py", "pywavelets", "scipy"]
      : []),
  ]);
  const archives = lab ? ["core.zip", "modules.zip"] : ["core.zip"];
  for (const archive of archives) {
    const response = await fetch(new URL(archive, import.meta.url));
    if (!response.ok) throw Error("Failed to load " + archive);
    py.unpackArchive(await response.arrayBuffer(), "zip");
  }
  const wheel = await (await fetch(new URL("torch.json", runtime))).json();
  await py.loadPackage(new URL(wheel, runtime).href);
  py.globals.set("_vdot", vdot);
  py.runPython(`
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
import torch, wasm_linalg
wasm_linalg.install_vdot(_vdot)
`);
  let backend = "PyTorch · Wasm";

  const native = mode === "native";
  const evaluate = (source) => py.runPythonAsync(source);
  const kernels = await connect(native);
  if (native) {
    const extension = await fetch(new URL("./native.so", import.meta.url));
    if (!extension.ok) throw Error("Build native.so before using ?native");
    py.FS.writeFile(
      "/native.so",
      new Uint8Array(await extension.arrayBuffer()),
    );
    py.registerJsModule("native_kernels", kernels.native());
    py.runPython("import native_backend; native_backend.install()");
    backend = "PyTorch · native WebGPU (experimental)";
  }
  py.globals.set("_nufft", kernels.nufft);
  py.runPython(
    "import pytorch_finufft.functional as _finufft; _finufft._kernel = _nufft",
  );
  return { py, evaluate, backend };
}
