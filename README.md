# torchjs

Run Python in a browser worker. PyTorch is built from source for single-threaded Wasm. The experimental WebGPU backend uses ATen PrivateUse1 and shares GPU storage across tensor views. The MR2 examples use the same FFT kernels for torch.fft and NUFFT.

On Linux with Git, uv, Node.js 24 or newer, curl, unzip and a C++ compiler, run `npm ci && npm run build`, then `npm start`. The first build downloads the compiler and PyTorch sources into `.build`. Set `MAX_JOBS` to control compilation. Use `npm run bundle` after Python or JavaScript edits. After changing CPU kernel sources, run `npm run build:kernels && npm run bundle`.

Open `http://127.0.0.1:8080/?native` in Chromium with WebGPU and JSPI. The default worker and `?gpu` also use WebGPU. Python `.cuda()` targets `webgpu:0`. Use `?cpu` for Wasm. Native operator coverage is incomplete. For a standalone worker, import `loadTorch` from `./torch.js` and call `const { evaluate } = await loadTorch()`, then `await evaluate("import torch")`. Set `CHROME` to your Chromium executable for `npm test`, `npm run test:native` and `npm run test:gpu`.

To run upstream PyTorch tests, pack them with `python3 tools/torch_tests.py .build/torch-src` and run, for example, `npm run test:torch -- test_view_ops --device cpu`. Use `npm run test:torch:gpu -- test_view_ops` to select PyTorch’s PrivateUse1 tests. MR2 is pinned to `next` at f33a75c7.

The Wasm build adapts fixes from [pyodide-pytorch](https://github.com/mmtftr/pyodide-pytorch). Kernel sources come from mrapp at 3648a2f. See [data attribution](data/README.md).
