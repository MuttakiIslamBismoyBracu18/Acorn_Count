# Acorn Counter

Tools to train a YOLOv8 acorn-counting model on drone imagery and run it
locally through a simple browser GUI.

## Scripts

| File | What it does |
|------|--------------|
| `train_acorn_counter.py` | Trains YOLOv8 on point-label JSON, sweeps the confidence threshold, and exports a deployable ONNX + `config.json`. Whole-image tiling. |
| `acorn_v2.py` | Same as above, **plus** crops each image to its crown bounding box before tiling (needs the newer JSON that includes a `boxes` field), and uses the YOLOv8-P2 head for small objects. This is the current training script. |
| `acorn_gui.py` | Local browser GUI. Pick **Legacy** or **New** model, drag in any number of images, get per-image acorn counts and a total. Runs the exported ONNX models. |

> Only one training script runs at a time. Use `acorn_v2.py` if your labels
> have crown `boxes`; use `train_acorn_counter.py` if they don't.

## 1. Set up the environment

Requires **Python 3.11**. From the project root:

```bash
# create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate           # macOS / Linux
# .\venv\Scripts\activate          # Windows PowerShell

# install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify the install (and check GPU acceleration):

```bash
python -c "import torch, onnxruntime, gradio; \
print('torch', torch.__version__, '| MPS', torch.backends.mps.is_available()); \
print('onnxruntime providers:', onnxruntime.get_available_providers())"
```

On Apple Silicon `MPS True` means training uses the GPU. On an NVIDIA box you'll
see `CUDAExecutionProvider`. Otherwise it runs on CPU (slower, still works).

## 2. Configure paths for your machine

Every script has hard-coded paths near the top that you **must** edit after
cloning. Search each file for the `CONFIG` block (training) or the `BASE`
constant (GUI).

### Training — `train_acorn_counter.py` and `acorn_v2.py`

```python
CODE_DIR = "/Users/muttakibismoy/UTK_YoloV8"          # project root
JSON_DIR = "/Users/muttakibismoy/UTK_YoloV8/Ishra_Label"   # folder of label .json files
IMG_DIR  = "/Users/muttakibismoy/UTK_YoloV8/Drone_Images"  # folder of drone .JPG images
```

`OUT_DIR`, `DATASET_DIR`, and `DEPLOY_DIR` are derived from `CODE_DIR`
automatically — you only need to fix these three. Point them at wherever you
cloned the data on your machine.

### GUI — `acorn_gui.py`

```python
BASE = "/Users/muttakibismoy/Acorn_Count/deploy"
```

The GUI expects four files under `BASE`:

```
deploy/
├── acorn_count_old.onnx    # Legacy model
├── config_old.json         # Legacy model settings
├── acorn_count.onnx        # New model
└── config.json             # New model settings
```

Change `BASE` to your cloned `deploy/` folder. If you renamed the model files,
update the `MODELS` dictionary right below `BASE` to match.

## 3. Train a model

```bash
source venv/bin/activate
python acorn_v2.py           # or: python train_acorn_counter.py
```

Key switches at the top of the file:

- `MODEL_VARIANT` — `"yolov8s-p2.yaml"` (accurate, slower) down to
  `"yolov8n.pt"` (fast, smaller). Start smaller if training crawls.
- `SWEEP_ONLY` — set `True` to skip training and only re-run the confidence
  sweep + ONNX export from an existing `best.pt` (fast; use it to re-tune the
  threshold without retraining).
- `RESUME` — `"auto"` continues an interrupted run from its last checkpoint.
- `EPOCHS`, `BATCH` — lower `BATCH` if you run out of GPU/MPS memory.

When it finishes, it writes `deploy/acorn_count.onnx` and `deploy/config.json`.
The console prints the chosen confidence threshold and expected validation MAE.

## 4. Run the GUI

```bash
source venv/bin/activate
python acorn_gui.py
```

Open the `http://127.0.0.1:7860` link it prints. Pick a model, drag in images,
click **Run Count**. The confidence slider starts at the selected model's
configured value; nudge it and re-run to see the effect, then bake a good value
back into that model's `config.json`.

## Notes

- **Model/config pairing:** each model uses its own `config.json` (threshold,
  tile size, IOU). Keep them together; a mismatched config gives wrong counts.
- **Whole-image vs crown:** the GUI runs the full image, so counts include any
  neighboring-tree acorns in frame. For a clean single-tree demo, use tightly
  cropped photos.
- **Tk not required:** the GUI is browser-based (gradio), so a pyenv Python
  built without `_tkinter` is fine.
