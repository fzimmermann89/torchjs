// Exercise the bundled worker in Chromium using local assets and Python test scripts.
import { chromium } from "playwright-core";
import { readFile, readdir } from "node:fs/promises";
const browser = await chromium.launch({
  executablePath: process.env.CHROME,
  args: [
    "--enable-unsafe-webgpu",
    "--enable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan",
    "--use-vulkan=native",
    "--use-angle=vulkan",
    "--ignore-gpu-blocklist",
    "--disable-vulkan-surface",
  ],
});
try {
  const page = await browser.newPage();
  let active;
  page.on("console", (m) => {
    const text = m.text();
    if (text.startsWith("Running {")) active = JSON.parse(text.slice(8)).id;
    console.log(text.slice(-1100));
  });
  page.on("pageerror", console.error);
  await page.route("https://localhost/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    try {
      await route.fulfill({
        path: "public" + (path === "/" ? "/index.html" : path),
      });
    } catch {
      await route.fulfill({ status: 404 });
    }
  });
  await page.goto("https://localhost/" + (process.argv[2] || ""));
  await page.waitForFunction(
    () =>
      !document.querySelector("#run").disabled ||
      /Startup failed|Worker error/.test(
        document.querySelector("#status").textContent,
      ),
    null,
    { timeout: 180000 },
  );
  const backend = await page.locator("#status").innerText();
  console.log(backend);
  if (/Startup failed|Worker error/.test(backend))
    throw Error(await page.locator("#log").innerText());
  if (process.argv[2] === "?gpu" && !backend.includes("WebGPU"))
    throw Error("GPU unavailable");
  await page.locator("#data").setInputFiles({
    name: "test.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("local file"),
  });
  await page.waitForFunction(() =>
    document.querySelector("#log").textContent.includes("/data/test.txt"),
  );
  const torchTests = process.argv[3] === "--torch";
  const upstream = torchTests || process.argv[3] === "--pytest";
  if (upstream)
    await page.evaluate(() => {
      const log = document.querySelector("#log");
      new MutationObserver((records) => {
        for (const r of records)
          for (const n of r.addedNodes)
            if (
              /^(Failure |Collected |Progress |Skipped |Module |Running )/.test(
                n.textContent,
              )
            )
              console.log(n.textContent.trim());
      }).observe(log, { childList: true });
    });
  const tests = new Set(await readdir("tests"));
  const custom = process.argv[3] === "--script";
  for (const name of custom
    ? ["check_script"]
    : upstream
      ? [torchTests ? "torch_upstream" : "upstream"]
      : [
          ...(backend.includes("WebGPU")
            ? [
                "check_native_backend",
                "check_storage",
                "check_transfer",
                "check_empty",
                "check_casts",
                "check_training_ops",
                "check_pooling",
                "check_depthwise",
                "check_networks",
                "check_indices",
                "check_tv",
                "check_maps",
                "check_conv",
                "check_spatial",
                "check_fft_extra",
                "check_linalg",
                "check_fourier",
                "webgpu_sense",
                "check_webgpu",
              ]
            : []),
          "check_training",
          "check_vdot",
          "check_native",
          "check_modl",
          "check_nufft_grad",
          "check_wavelet",
          "check_nufft",
          "check_grad",
          "check_extra",
          "radial",
          "checks",
          "iterative",
          "brain",
          "demo",
          "sense",
          "decay",
          "fit",
          "audit",
        ]) {
    const file = name + ".py";
    const files = custom
      ? process.argv.slice(4)
      : [(tests.has(file) ? "tests/" : "web/") + file];
    if (!files.length) throw Error("--script requires a Python file");
    let script = (
      await Promise.all(files.map((file) => readFile(file, "utf8")))
    ).join("\n");
    if (upstream) {
      const paths = process.argv.slice(4);
      script =
        "paths = " +
        JSON.stringify(paths.length || torchTests ? paths : ["tests"]) +
        "\n" +
        script;
    }
    if (name === "audit") script += "\nassert not failures, failures\n";
    if (name === "iterative")
      script += "\n" + (await readFile("tests/check_reco.py", "utf8"));
    if (name === "fit") script += "\nassert 65<t2.item()<85\n";
    if (name === "checks")
      script +=
        "\nfrom pathlib import Path; assert Path('/data/test.txt').read_text() == 'local file'\n";
    if (name === "brain") {
      script =
        script +
        "\nassert image.data.dtype == torch.complex64\nassert abs(rss.mean().item()-3.118020)<1e-4\n";

      const ref = await readFile("tests/reference.npy").catch(() => null);
      if (ref)
        script += `
import io, base64, numpy as np
ref = np.load(io.BytesIO(base64.b64decode("${ref.toString("base64")}")))
error = np.linalg.norm(rss.numpy()-ref)/np.linalg.norm(ref)
print("Relative pixel error",error)
assert error < 1e-5
`;
    }
    await page.locator("#code").fill(script);
    // A fatal Wasm trap can leave the worker unable to send its completion message.
    const fatal = Promise.withResolvers();
    if (torchTests) {
      const crashed = (cause) =>
        fatal.reject(
          new Error(
            active
              ? `Worker failed in ${active}. Resume with --after ${active}`
              : "Worker failed",
            { cause },
          ),
        );
      page.once("pageerror", crashed);
      page.once("crash", () => crashed(new Error("Chromium renderer crashed")));
      page.on("console", (message) => {
        if (message.text().includes("Pyodide has suffered a fatal error"))
          crashed(new Error(message.text()));
      });
    }
    await Promise.race([
      fatal.promise,
      page
        .click("#run")
        .then(() =>
          page.waitForFunction(
            () => !document.querySelector("#run").disabled,
            null,
            { timeout: upstream ? 3600000 : 180000 },
          ),
        ),
    ]);
    const log = await page.locator("#log").innerText();
    // Progress is already streamed. Keep the final summary intact, since
    // console events truncate long JSON records.
    const output = upstream
      ? log.replace(
          /^(Failure|Collected|Progress|Skipped|Module|Running) \{.*$/gm,
          "",
        )
      : log.split("CPU: registered at")[0].slice(-3600);
    console.log(name, output);
    if (!(await page.locator("#status").innerText()).includes("Complete"))
      throw Error(name);
    if (!upstream && !name.startsWith("check") && !["audit"].includes(name))
      await page.waitForFunction(
        () => document.querySelector("img")?.naturalWidth > 100,
      );
    if (name === "sense" && !(Number(log.split(" ").at(-1)) < 0.001))
      throw Error("CG did not converge");
  }
} finally {
  await browser.close();
}
