Mandatory rules for AI coding agents contributing to this repo. Direct user instructions win — flag the conflict when they do.

## Repository layout

```text
.
├── .github/workflows/docker.yml  # Builds and publishes the amd64 server image.
├── artifacts/docker/
│   ├── server.dockerfile         # amd64 Triton server.
│   ├── xavier_server.dockerfile  # Jetson Triton server; not built by CI.
│   └── installers/               # Docker image installation scripts.
├── assets/                       # README images and example inputs.
├── model_export/                 # PyTorch to ONNX export scripts.
├── model_repository/             # ONNX models: <model>_onnx/config.pbtxt and 1/*.onnx (Git LFS).
├── model_repository_trt/         # TensorRT configs: <model>_trt/config.pbtxt; 1/*.plan is built per GPU, gitignored.
├── model_trt/convert_models.sh   # Builds each missing plan from its ONNX model.
├── triton_client/                # One gRPC client and example per model.
│   ├── superpoint.py             # Keypoints and descriptors.
│   ├── lightglue.py              # Matches between two images' SuperPoint features.
│   ├── flexglue.py               # Matches between any keypoints, through dense features.
│   ├── depthanything3.py         # Depth, confidence, and cameras for five views.
│   ├── salad.py                  # Global image descriptors.
│   ├── segformer.py              # ADE20K semantic segmentation.
│   └── logging_utils.py          # Shared logging setup.
├── run_server_onnx.sh            # Serves model_repository/ on the GPU.
├── run_server_cpu.sh             # Serves model_repository/ on the CPU.
├── run_server_trt.sh             # Builds missing plans, then serves model_repository_trt/.
└── README.md                     # Setup, usage, and supported models.
```

Run the server scripts from the repo root; they mount the current directory and serve gRPC on port 8001. There are no automated tests: start a server, then run the changed model's client, e.g. `python triton_client/lightglue.py`. Say so when you could not.

## 1. Read the README before starting a task

## 2. Update the README and the layout above after changing code

## 3. Keep a model's files in step

* Adding, replacing, or removing a model touches its ONNX file, both `config.pbtxt` files, `model_trt/convert_models.sh`, its client, and the README.
* Keep one ONNX file per model directory, named by `default_model_filename`.
* Tensor names, types, and shapes in `config.pbtxt` must match the ONNX graph.
* `convert_models.sh` skips a plan that already exists. Give a changed ONNX model a new filename, or the old plan keeps being served.
* EasyGaussianSplatting uses this repo as a submodule: it puts `triton_client/` on `sys.path` and reads `model_repository/` directly. Clients import each other by bare module name; keep that, and flag any change to client interfaces, model paths, or tensor shapes in the PR.

## 4. Keep prose and comments concise

* Docs: tight prose. One sentence beats two. Cut hedges, narration, and sentences that restate a heading.
* Code comments: add one only when a reader can't derive the why from the identifiers and structure. One short line, not a docstring paragraph.

## 5. Destructive-action discipline

No force-push, `git reset --hard`, branch deletion, or `--no-verify` without explicit user confirmation this session.

* Treat LFS-tracked files (`*.onnx`) as append-only unless the user asks to replace or remove them. Run `git lfs install` before `git add` on one.
* Never commit `*.plan` files or anything under `data/`.

## 6. Scope discipline

* Broad reshuffles ship separately; a drive-by within the files you're already touching is fine.
* No backwards-compatibility shims or feature flags for hypothetical callers. Change every call site in the same PR.
* Hoist duplicated logic into a shared helper when the lift is small and stays within the files you're changing.

## 7. Prefer the simplest design that solves the concrete problem

Don't add abstraction layers, configurable knobs, or extension points "in case we need them later."

## 8. Name things fully; avoid abbreviations

Prefer the unabbreviated English word. Keep short forms only when standard (`src`, `id`, `_ms`, `json`, `url`, `onnx`, `trt`).
