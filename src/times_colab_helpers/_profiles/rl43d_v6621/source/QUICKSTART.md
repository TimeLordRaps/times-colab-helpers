# Run the model and its scene harness

Everything specific to this model lives in this Hugging Face repository: native
weights, tokenizer/processor, setup script, command-line harness, examples,
Three.js renderer, local Three.js asset, agent instructions, and provenance.
After downloading the repository, consumer runs use local model files. They do
not need the owner's Google Drive, source datasets, training caches, or a second
project repository.

## 1. Download this repository

While the repository is private, authenticate with a Hugging Face account that
has access. If the CLI is not already installed:

```bash
python -m pip install huggingface-hub==1.33.0
hf auth login
hf download TimeLordRaps/Qwen3.5-9B-3D-AGENT --local-dir Qwen3.5-9B-3D-AGENT
cd Qwen3.5-9B-3D-AGENT
```

An existing Hugging Face login or `HF_TOKEN` environment secret also works; do
not paste tokens into scripts. For an exact repeat, add `--revision COMMIT_SHA`
using the verified commit from the publication receipt. Download the whole
repository, including the ten native weight shards. A Git clone containing LFS
pointer files is not a complete model download.

## 2. Run one setup command

Use **Python 3.11–3.13**. From the downloaded repository:

```bash
python setup_harness.py
```

The script creates `.venv-harness`, installs pinned inference and rendering
dependencies, installs the matching headless Chromium, checks package integrity,
runs a real CPU WebGL smoke test, and checks the native model inventory. The
normal path uses NVIDIA CUDA on Linux/Windows when an NVIDIA GPU is detected;
otherwise it installs CPU PyTorch. Setup does not load the 9B model.

On a minimal Ubuntu/Debian installation that needs Chromium system libraries,
use `python setup_harness.py --with-system-deps`; installing those OS libraries
may require administrator access. Windows does not require that flag. A verified
official Linux browser archive is available as a fallback if the usual
Playwright download fails. Rerunning setup reuses the local environment and
already installed packages. Every setup attempt writes its own receipt.

The exact installed versions are recorded in
`.harness-setup/<run>/installed.txt`. PyTorch 2.14.1 and torchvision 0.29.1 are
paired with Transformers 5.17.0; Playwright 1.64.1 supplies its matching browser.
There is no native CUDA-extension build step. Setup initially needs internet
access for ordinary Python packages and the browser.

## 3. Generate and render a scene

```bash
python run_harness.py run --prompt-file examples/island.txt
```

Or provide a task directly:

```bash
python run_harness.py run --prompt "Create an interactive solar system with orbit controls and a speed slider."
```

The launcher automatically uses `.venv-harness`; you do not need to activate it.
Results go into a new `runs/` directory for each command. Read the printed
`result.json` path for exact artifact locations. Outputs include the raw model
response, extracted HTML when complete, generation settings/termination details,
browser errors, and three screenshots covering the initial view and camera
interaction. A supplied `--output` path must be new so prior evidence is kept.

The renderer serves the exact Three.js 0.160.0 module from this repository,
blocks other HTTP requests and WebSocket connections, and disables service
workers. Scenes may refer to the contract's Three.js URL;
the harness intercepts it locally. The saved HTML is intended to be tested
through this renderer. Opening it directly in an ordinary browser may contact
the CDN.

## Other commands

```bash
# Inspect dependencies, native files, and packaged asset hashes.
python run_harness.py doctor

# Also hash the full native weights; this reads approximately 18.84 GB.
python run_harness.py doctor --verify-weights

# Exercise Chromium/WebGL without model inference.
python run_harness.py smoke

# Generate HTML without rendering.
python run_harness.py generate --prompt-file examples/kinetic_sculpture.txt

# Render an existing scene.
python run_harness.py render --html path/to/scene.html

# Allow up to two repairs using observed browser execution errors.
python run_harness.py run --prompt-file examples/island.txt --repair-attempts 2
```

For browser-only use, `python setup_harness.py --render-only` installs and tests
the renderer without PyTorch or model weights. To select a PyTorch build
explicitly, use `--torch-backend cu130`, `cu126`, or `cpu`; these options use the
official PyTorch package index. Full setup should be run before generation.

## Hardware, limits, and evidence

The native BF16 model files total approximately **18.84 GB**, before Python
packages and browser files. Inference needs additional memory for activations
and generation state; available VRAM and output length determine what fits.
The harness reports the detected device and memory. CPU generation is an
explicit opt-in with `--device cpu`, uses substantial system memory, and can be
very slow. No speed or consumer-GPU capacity claim is made by a CPU smoke test.

Defaults preserve the selected sampling profile: seed 3407, temperature 0.6,
top-p 0.9, top-k 20, and thinking enabled. Output uses **all remaining model
context** and stops at EOS. There is no default token quota or generation time
cap. This does not guarantee that a full context fits your VRAM: choose an
explicit `--max-new-tokens` budget when needed for your device or task.

`--max-seconds` is an optional Transformers cooperative deadline. It excludes
model loading, and an in-progress forward pass may exceed it. Flags are
documented by `python run_harness.py run --help`. An explicit token/time limit
or exhausted model context is recorded as a limit and is never reported as a
successful completed generation. HTML examples inside a properly delimited
thinking block are separated before the final HTML document is extracted;
malformed or unclosed reasoning boundaries fail.
Input is not silently truncated. Automatic repair is off by default and bounded
to at most three extra attempts when requested.

A successful render means the scene executed and produced browser evidence. It
does not mean an independent visual judge verified the requested objects,
appearance, or interactions. This harness runs no remote or 27B quality judge.
Training/export, model generation, browser rendering, and benchmark results are
separate evidence types. The release's benchmark and gradient-study status is
documented in its provenance.

## If setup or a run fails

- **Access denied during download:** use an authorized Hugging Face account. The
  model remains private during testing.
- **Missing manifest, weights, or LFS pointers:** download the complete release
  revision. The historical adapter-only revision is not this full package.
- **Missing browser libraries:** rerun setup with `--with-system-deps` on a
  supported Linux host, or install the libraries reported by Playwright.
- **CUDA unavailable:** check the installed NVIDIA driver and use an official
  supported backend. `--torch-backend cu126` is available for a compatible older
  driver; CPU inference requires explicit `--device cpu`.
- **Out of memory or incomplete output:** preserve the failed result, then
  adjust `--max-new-tokens` to fit the device and task. Changes are recorded in
  the next result. Do not treat a clipped response as a completed scene.
- **Harness integrity mismatch:** restore the changed file from the chosen
  commit. `harness_manifest.json` records each bundled file's size and SHA256;
  `native_release_manifest.json` binds the native source export separately.

Agents should begin with [AGENTS.md](AGENTS.md). Upstream dependency instructions
are available in the [PyTorch installation archive](https://pytorch.org/get-started/previous-versions/)
and [Playwright browser documentation](https://playwright.dev/python/docs/browsers).
