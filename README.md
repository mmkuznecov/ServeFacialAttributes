# ServeFacialAttributes

Analyze one or more faces in a photograph through FastAPI or the same Python pipeline locally. An image is decoded once. Each detected face has a bounding box, optional landmark points, cached crops, feature results and errors. Only requested features and their prerequisites run.

[Model registry](models/registry.yaml) · [Skin color method](docs/skin-color.md) · [Original models and weight provenance](docs/original-models.md) · [Original TorchServe report](techreport.pdf)

## Run locally

Use Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). Run commands from the repository root. The base profile requires the small [YuNet detector](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). Its download is pinned by SHA-256.

```bash
uv sync --locked --python 3.11
source .venv/bin/activate
python -m utils.download yunet
python processing_pipeline.py tests/test_images/*.jpg
sh entrypoint.sh
```

Open [FaceLab](http://127.0.0.1:8000/) to try the service. FastAPI serves the UI and [five sample photos](docs/demo-images.md) locally. The analysis page runs the first portrait on load. Choose another example or drop a JPEG, PNG or WebP onto the page. Select a face by its box, toggle landmarks, choose a profile or individual features, and download the JSON response. The [model catalog](http://127.0.0.1:8000/#models) shows file availability and loaded models. A missing checkpoint disables affected choices.

[Swagger UI](http://127.0.0.1:8000/docs) and the HTTP API are also available.

```bash
curl -fsS 'http://127.0.0.1:8000/v1/analyze?profile=fast' \
  -H 'Content-Type: image/jpeg' --data-binary @tests/test_images/bald.jpg
```

For the skin profile, install CMake, make and a C++ toolchain before building dlib. Run the following before starting the server. Keep the same extras on subsequent syncs.

```bash
uv sync --locked --extra geometry
python -m utils.download yunet dlib_face_segmentation
python processing_pipeline.py --profile skin tests/test_images/bald.jpg
```

The [81-point predictor](https://github.com/codeniko/shape_predictor_81_face_landmarks) supplies region polygons. Check each model's terms for your application. No model is downloaded during request handling.

```bash
curl -fsS http://127.0.0.1:8000/v1/analyze \
  -F image=@tests/test_images/bald.jpg \
  -F features=quality,apparent_skincolor,ita -F max_faces=4
python processing_pipeline.py --server http://127.0.0.1:8000 --profile skin tests/test_images/*.jpg
```

The CLI emits one JSON object per file. It reuses the registry locally or a single connection pool in server mode.

## Public neural checkpoints

```bash
uv sync --locked --extra geometry --extra neural
source .venv/bin/activate
python -m utils.download --all-pinned
sh entrypoint.sh
```

The downloader checks SHA-256 before replacing a file. The six pinned files cover YuNet, YOLOv8n-face, dlib, MiVOLO, 6DRepNet360 and ArcFace. See [sources and limitations](docs/original-models.md#verified-downloads). In FaceLab select **Поза и возраст** or use **Свой профиль** to select ArcFace. The default detector is YuNet. Start with `FACE_DETECTOR=face_detection sh entrypoint.sh` to use YOLO instead. The same variable applies to the Python CLI and benchmark.

```bash
python processing_pipeline.py --profile pose_age src/web/group.webp
curl -fsS 'http://127.0.0.1:8000/v1/analyze?features=quality,age,headpose,arcface,ita,apparent_skincolor' \
  -H 'Content-Type: image/webp' --data-binary @src/web/group.webp
```

The original seven ResNet classifiers and the DeepLab checkpoint still require external files. `--all-pinned` only installs models with a configured URL and digest. Downloaded weights are ignored by Git.

## API

| Route | Purpose |
|---|---|
| `POST /v1/analyze` | Raw JPEG, PNG, WebP or octet-stream body, or one multipart `image` file |
| `GET /v1/models` | Model metadata, file presence, loaded models and active detector |
| `GET /v1/profiles` | Named sets of requested features |
| `GET /health/live` | Process liveness |
| `GET /health/ready` | Detector loaded successfully at startup |
| `GET /v1/resources` | Process CPU, RSS, threads, CUDA memory, occupied slots, request counts and latency history |
| `GET /metrics` | Prometheus process gauges, duration histograms and per-feature errors |

Pass either `profile` or a comma-separated `features` list. Query parameters take precedence over matching multipart fields. `max_faces` defaults to 8 and accepts 1–16. Only static images up to 10 MiB, 12 million pixels and 16,384 pixels per side are accepted.

| Profile | Results | Prerequisites beyond the base |
|---|---|---|
| `detect` | Boxes, scores and detector landmarks | None |
| `fast` (default) | Detection plus face dimensions, mean luma, Laplacian variance and fraction of clipped pixels | None |
| `skin` | Quality, apparent color and nose ITA | Geometry extra and dlib weights |
| `pose_age` | Quality, head pose in degrees and estimated age in years | Neural extra and pinned headpose and age checkpoints |
| `portrait` | Quality, head pose, glasses, beard and baldness | Neural extra and matching checkpoints |
| `parsing` | DeepLab class map and apparent color using class 1 | Neural extra and DeepLab weights |

Coordinates are pixel `[left, top, right, bottom)` after EXIF orientation. YuNet returns five points in detector order, starting with the two eyes. IDs are request-local in descending detection confidence. No faces yields HTTP 200 with an empty `faces` array. Segmentation outputs include `schema`, raster dimensions and `labels_png` (base64). Map each mask to the corresponding face box with nearest-neighbor resampling. Intermediate masks stay in memory unless explicitly requested.

Inspect each face's `errors` even on HTTP 200. Missing optional weights produce `unavailable`, downstream features report `dependency_failed` and unusable samples report `insufficient_data`. The top-level `models` map describes the planned versions for the detected faces. Check the results and errors for successful execution. Invalid uploads or options return 400, 413, 415 or 422. A saturated instance returns 503 with `Retry-After`. A deadline exceeded returns 504. A failed detector startup requires fixing the files and restarting the process.

## Python and registry

```python
from pathlib import Path
from src.analysis.pipeline import Pipeline

pipeline = Pipeline()
result = pipeline.analyze(Path("tests/test_images/bald.jpg").read_bytes(), profile="fast")
for face in result.faces:
    print(face.face_id, face.bbox, face.results, face.errors)
```

[Registry configuration](models/registry.yaml) is the single source for runtime models. Set `FACE_CONFIG` to use another catalog. Weight paths are relative to the YAML file. Configure an HTTPS `url` and `sha256` for automatic download with `python -m utils.download --config path/to/registry.yaml NAME`. Existing files with a configured checksum are checked on first load. Only provision trusted local checkpoints. Update the version and digest when replacing a model.

* For existing adapter kinds, add a YAML entry and optionally include it in profiles. A classifier reads `index_to_name.json` one directory above its weights directory. For example, `glasses/weights/glasses_weights.pth` uses `glasses/index_to_name.json`.
* For new implementations, register a factory in [adapters.py](src/analysis/adapters.py) with the [Detector or FaceModel interface](src/analysis/registry.py). A face model must return one output per input in order. Dependencies in `requires` are evaluated once. Explicitly mark new detector kinds in `DETECTORS`.
* Neural adapters accept `device` values `auto`, `cpu` and `cuda`. Classifiers use `face`, `context` or eye-rotated `aligned` crops. The pinned YOLO checkpoint supplies five landmarks. A custom detector without eye landmarks cannot produce aligned crops.
* Install `uv sync --locked --extra geometry --extra neural` for the full native runtime. The repository does not contain trained PyTorch checkpoints. Provide the files listed in the registry. The age adapter expects a face-only, age-only MiVOLO checkpoint. Validate crop and normalization choices against your own evaluation set before comparing versions.

## Resource monitoring

Open [Resources](http://127.0.0.1:8000/#resources) for live charts. A single worker keeps 60 samples at one-second intervals in memory. CPU usage of 100% corresponds to one busy logical core. RSS measures resident process memory. The peak is the highest observed sample and can miss short spikes. CUDA counters cover allocated and reserved PyTorch memory across initialized CUDA devices. They stay empty until CUDA is active.

Request totals count calls entering the analysis handler, including the gallery. HTTP failures include overload and timeout responses. Last latency and P95 cover up to 100 recent HTTP 200 responses, including upload and serialization. Per-face errors are tracked separately in Prometheus. Each worker maintains its own samples. Use one worker for consistent charts or scrape individual workers via Prometheus. Host, container-wide and browser memory are outside this measurement.

To compare profiles on Linux or macOS, run the following from the activated environment. Omit `skin` without the geometry extra and weights.

```bash
python -m utils.benchmark_resources --profiles fast skin --requests 100 --concurrency 2
python -m utils.benchmark_resources --profiles fast skin --requests 100 --concurrency 2 --image src/web/group.webp
FACE_OPENCV_THREADS=1 python -m utils.benchmark_resources --profiles fast
```

The benchmark starts an isolated worker per profile on a temporary loopback port. It measures one second of idle CPU, sends a warm-up request, then runs the specified load and samples RSS about every 20 ms. The default image is `src/web/demo.webp`. The client reports HTTP round-trip times, average worker CPU and throughput. It fails on missing faces, HTTP errors or per-face errors. Concurrency sets both client parallelism and worker capacity. `FACE_OPENCV_THREADS` configures OpenCV at startup. Its effect depends on the OpenCV backend and excludes other libraries.

### Example measurements

On an Apple M4 with Python 3.11.12, one native Uvicorn process, default OpenCV settings and two concurrent clients, each run used 100 requests after one warm-up. Both images are 1536 × 1024 WebP files. Idle RSS before the first request was 79–81 MiB and idle CPU was 0.2–0.3%. The first `skin` request took about 0.8 seconds including lazy loading. These short runs describe the supplied samples. They do not establish a memory limit for larger images or additional models.

| Image | Profile | Mean CPU | Sampled peak RSS | P50 | P95 | Images/s |
|---|---|---:|---:|---:|---:|---:|
| One face | fast | 474% | 416 MiB | 62.8 ms | 65.0 ms | 31.63 |
| One face | skin | 387% | 514 MiB | 94.1 ms | 97.3 ms | 21.05 |
| Three faces | fast | 483% | 382 MiB | 63.5 ms | 65.4 ms | 31.31 |
| Three faces | skin | 257% | 494 MiB | 189.9 ms | 196.0 ms | 10.45 |

For the `pose_age` profile, the same machine ran 30 requests on one portrait per detector with two concurrent clients. Each worker started fresh. First-request times exclude detector startup.

| Detector | First request | Mean CPU | Sampled peak RSS | P95 after warm-up | Images/s |
|---|---:|---:|---:|---:|---:|
| YuNet | 2.91 s | 291% | 1,055 MiB | 202 ms | 10.66 |
| YOLOv8n-face | 1.39 s | 313% | 1,266 MiB | 236 ms | 9.97 |

```bash
python -m utils.benchmark_resources --profiles pose_age --requests 30
FACE_DETECTOR=face_detection python -m utils.benchmark_resources --profiles pose_age --requests 30
```

## Deployment and performance

```bash
docker build --build-arg GEOMETRY=1 -f deployment/Dockerfile -t face:local .
bash deployment/smoke.sh face:local
docker run --rm -p 127.0.0.1:8000:8000 face:local
```

Omit `GEOMETRY=1` for the smaller base image and use `bash deployment/smoke.sh face:local fast`. Add `--build-arg NEURAL=1` for PyTorch. Mount extra weight directories read-only at their individual paths, for example `/app/models/glasses/weights`. The image excludes local weights and fetches only pinned artifacts during build. It runs as UID 10001.

Local startup listens on loopback. Set `FACE_API_KEY` to require `Authorization: Bearer <key>` for analysis, model metadata and metrics. The CLI reads the same variable. The browser prompts for the key and keeps it in page memory. Health probes, API documentation, the UI shell and example images remain public. The resource endpoint requires the same key as analysis. Use TLS and access controls before exposing the service. No images, response masks or embeddings are logged by the application. Multipart uploads can spill to temporary files during parsing. Restrict the deployed catalog to the features needed by your clients.

`FACE_CAPACITY` (default 2) bounds concurrent uploads and inference per process. `FACE_TIMEOUT` (default 30 seconds) includes upload and inference. Native calls already running retain their slot until completion. The default server runs one process. Multiple server processes each allocate their own model copies. Features execute in dependency order, and the neural batch adapters group faces within an image. Per-model locks protect stateful predictors across requests.

[Avito Aqueduct](https://github.com/avito-tech/aqueduct) supports [batching across tasks](https://github.com/avito-tech/aqueduct/blob/main/docs/batching.rst) and shared-memory transfers between processes. This service keeps images in one process. Consider a separate Aqueduct worker for a measured bottleneck when cross-request batches improve throughput. Compare P95, queue wait, peak RAM and GPU memory against this baseline before changing the deployment.

## Tests and CI

For the optional browser test, run the geometry service locally on port 8000 with the default catalog and authentication disabled. With Chrome and Node.js installed, run in a second terminal from the repository root.

```bash
tools_dir=$(mktemp -d)
npm install --prefix "$tools_dir" playwright@1.66.1
NODE_PATH="$tools_dir/node_modules" node tests/web/smoke.cjs
```

Run the Python tests separately.

```bash
uv sync --locked
.venv/bin/python -m pytest -m 'not models'
uv sync --locked --extra geometry
.venv/bin/python -m utils.download yunet dlib_face_segmentation
.venv/bin/python -m pytest -q
```

[GitHub Actions](.github/workflows/ci.yml) checks Python 3.11 and 3.12, builds the geometry image and posts a real photograph to a temporary container. The manual neural job runs the real public checkpoints with both detectors and exercises the supported legacy handlers. It also tests serialization with synthetic weights and runs `python -m tests.neural.synthetic_legacy` to check the classifier and DeepLab handlers with random parameters in a temporary directory. Synthetic parameters test tensor shapes and serialization only. To run the original suite with your own checkpoints, use `uv sync --locked --all-extras` then `.venv/bin/python -m pytest tests/handler_tests`.

For load tests, include `--extra load` when syncing and start a separate server. Then run the following.

```bash
FACE_PROFILE=skin .venv/bin/locust -f tests/stress_test/locustfile.py \
  --host=http://127.0.0.1:8000 --headless -u 2 -r 2 -t 30s
```

## Migration from TorchServe

FastAPI replaces the former network fan-out and MAR build at startup. Nox and the separate requirements lists have been replaced by locked dependency groups and CI. The original `/predictions/{model}` endpoints are only available through the optional [archived TorchServe runtime](https://github.com/pytorch/serve). To package a selected subset, activate the environment after `uv sync --locked --all-extras`, download the pinned geometry weights, then run `bash generate_mares.sh ita dlib_face_segmentation apparent_skincolor`. The equivalent legacy start command is `bash start_torchserve.sh ita dlib_face_segmentation apparent_skincolor` and requires Java and TorchServe's token authentication. All three legacy listeners bind to loopback.

Legacy detection preserves center-based `boxes` and adds `xyxy` and `scores`. The DeepLab handler now returns class IDs instead of RGB colors. The skin handler returns aggregates by default and accepts `return_raw_values: true` for the original pixel arrays. See the [estimator changes](docs/skin-color.md) before reusing old thresholds.
