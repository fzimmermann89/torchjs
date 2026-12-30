// Connect the Python editor, local file uploads and plot display to the worker.
const get = (id) => document.getElementById(id);
const code = get("code"),
  run = get("run"),
  status = get("status");
const log = get("log"),
  plots = get("plots");
let worker, backend;
function start() {
  worker?.terminate();
  get("add").disabled = run.disabled = true;
  log.textContent = "";
  plots.replaceChildren();
  status.textContent = "Starting Python…";
  worker = new Worker("./worker.js" + location.search, { type: "module" });
  worker.onerror = (event) => {
    status.textContent = "Worker error";
    log.textContent = event.message;
  };
  worker.onmessage = ({ data: { type, value } }) => {
    if (type === "progress") status.textContent = value;
    if (type === "ready") {
      backend = value;
      status.textContent = backend;
      get("add").disabled = run.disabled = false;
      log.textContent = "Ready. Run the example or open a Python script.";
    } else if (type === "log") log.append(value + "\n");
    else if (type === "plot") {
      const img = new Image();
      img.alt = "Matplotlib figure";
      img.src = URL.createObjectURL(new Blob([value], { type: "image/png" }));
      img.onload = () => URL.revokeObjectURL(img.src);
      plots.append(img);
    } else if (type === "done") {
      status.textContent =
        backend + (value ? " · Complete" : " · Python error");
      get("add").disabled = run.disabled = false;
    } else if (type === "error") {
      status.textContent = "Startup failed";
      log.textContent += value;
    }
  };
}
run.onclick = () => {
  get("add").disabled = run.disabled = true;
  status.textContent = "Running…";
  log.textContent = "";
  plots.replaceChildren();
  worker.postMessage(code.value);
};
get("restart").onclick = start;
get("open").onclick = () => get("file").click();
get("file").onchange = async (e) => {
  code.value = await e.target.files[0].text();
};
get("examples").onchange = async () => {
  code.value = await (await fetch(get("examples").value + ".py")).text();
};
code.onkeydown = (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    run.click();
  }
  if (e.key === "Tab") {
    e.preventDefault();
    code.setRangeText("    ", code.selectionStart, code.selectionEnd, "end");
  }
};
await get("examples").onchange();
start();

get("add").onclick = () => get("data").click();
get("data").onchange = (e) => {
  for (const file of e.target.files) worker.postMessage({ file });
  e.target.value = "";
};
