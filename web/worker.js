// Run one Pyodide session per worker and send text and Matplotlib plots to the lab.
import { loadTorch } from "./torch.js";

const send = (type, value) => postMessage({ type, value });
async function start() {
  const query = new URLSearchParams(location.search);
  const mode = query.has("cpu") ? "cpu" : "native";
  send("progress", "Loading PyTorch…");
  const { py, evaluate, backend } = await loadTorch({
    mode,
    lab: true,
    stdout: (line) => send("log", line),
    stderr: (line) => send("log", line),
  });
  py.FS.mkdir("/data");
  py.FS.writeFile(
    "brain.h5",
    new Uint8Array(await (await fetch("brain.h5")).arrayBuffer()),
  );
  py.registerJsModule("display_plot", {
    show: (bytes) => send("plot", bytes.toJs()),
  });
  send("progress", "Importing MR2 and Matplotlib…");
  py.runPython(`
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import io, display_plot, torch
import wasm_io
import wasm_sparse
wasm_sparse.install()
import mr2
wasm_io.install()
def _show(*args, **kwargs):
    for num in plt.get_fignums():
        fig = plt.figure(num)
        output = io.BytesIO()
        fig.savefig(output, format="png", bbox_inches="tight")
        display_plot.show(output.getvalue())
        plt.close(fig)
plt.show = _show
`);
  onmessage = async ({ data }) => {
    if (data.file) {
      try {
        const name = data.file.name;
        if (!name || name.includes("/") || name === "." || name === "..")
          throw Error("Invalid filename");
        py.FS.writeFile(
          "/data/" + name,
          new Uint8Array(new FileReaderSync().readAsArrayBuffer(data.file)),
        );
        send("log", "Available at /data/" + name);
      } catch (error) {
        send("log", String(error));
      }
      return;
    }
    try {
      const result = await evaluate(data);
      result?.destroy?.();
      py.runPython("_show()");
      send("done", true);
    } catch (error) {
      send("log", String(error));
      py.runPython('plt.close("all")');
      send("done", false);
    }
  };
  send("ready", backend);
}
start().catch((error) => send("error", String(error)));
