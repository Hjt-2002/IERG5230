# IERG5230 project source

The browser client, inference service, video evaluation, and EdgeBoost comparison retain their original relative paths. Run commands from the top of this folder.

## Setup

The app was developed with Python 3.13 and an NVIDIA GPU. The included requirements select the CUDA 13.0 build of PyTorch. The plotting script additionally uses Matplotlib. The application uses OpenSSL to generate local HTTPS certificates when it starts.

```text
python -m pip install -r har_initial/requirements.txt numpy huggingface-hub matplotlib
python -B har_initial/policy.py
python -B har_initial/app.py
```

The policy check uses synthetic inputs. Starting the app loads models, creates local runtime files, and prints the browser address. The default port is 8000. Initial model downloads and the browser inference library require network access. Live verification can send activity text and recent camera frames to the configured server.

## Source map

| Path | Purpose |
| --- | --- |
| `har_initial/app.py` | Browser endpoints and verification service |
| `har_initial/static/` | Camera interface and browser model worker |
| `har_initial/policy.py`, `har_initial/vlm.py` | Confidence, consistency, model inference and phrase matching |
| `har_initial/eval_stream.py` | One-frame-per-second replay with buffered verification |
| `har_initial/eval_clients.py`, `har_initial/eval_client_timeline.py` | Shared inference queue and client timing |
| `har_initial/eval_edgeboost.py` | Calibrated single-frame comparison |
| `har_initial/eval_video.py`, `har_initial/eval_har.py` | Video preparation, earlier video evaluation and still-image evaluation |
| `IERG5230_final/Analysis/` | Replay, paired comparisons and chart generation |

## Evaluation inputs

This source distribution omits datasets, model weights, inference caches, generated results, local certificates, installed environments and report files. The one-frame-per-second replay and the calibrated comparison generate inputs for the analysis scripts. Evaluation can download substantial datasets and run GPU inference.

`replay_grid.py` requires cached predictions and original frame images. `summarize_grid.py` reads the resulting paired CSVs. `plot_comparison.py` also needs the separate timing summary at `IERG5230_final/Analysis/data/compute_times.csv`. Those inputs are excluded here. The repository's client timeline script covers the shared inference queue. The separate radio-scheduling simulator is outside this source distribution.
