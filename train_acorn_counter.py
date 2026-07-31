"""
Acorn Counter — Train YOLOv8 on JSON point labels and export a drop-in ONNX.
(v2 — Windows-safe: resilient checkpoint write + auto-resume)

If the [Errno 22] crash still happens after this, the cause is environmental:
  - free space on the drive holding OUT_DIR,
  - OUT_DIR must NOT be inside OneDrive / a network / exFAT folder,
  - Windows Defender "Controlled folder access" must not block writes.
"""

# -- Resilient checkpoint write (MUST be before importing ultralytics) ------
import pathlib, time
_ONE_GB = 1 << 30
def _safe_write_bytes(self, data):
    """Retries transient OSErrors and writes in <=1GB chunks (Windows
       f.write() rejects >2GB in one call). Fixes the epoch-save crash."""
    mv = memoryview(bytes(data))
    last_err = None
    for attempt in range(5):
        try:
            with open(self, "wb") as f:
                for i in range(0, len(mv), _ONE_GB):
                    f.write(mv[i:i + _ONE_GB])
            return len(mv)
        except OSError as e:
            last_err = e
            time.sleep(1.0)
    raise last_err
pathlib.Path.write_bytes = _safe_write_bytes
# ---------------------------------------------------------------------------

import os, json, glob, random, shutil
import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms
from sklearn.model_selection import train_test_split

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw): return x

from ultralytics import YOLO

# ==== CONFIG — edit paths to match your machine ============================
CODE_DIR    = "/Users/muttakibismoy/UTK_YoloV8"
JSON_DIR    = "/Users/muttakibismoy/UTK_YoloV8/Ishra_Label"
IMG_DIR     = "/Users/muttakibismoy/UTK_YoloV8/Drone_Images"
OUT_DIR     = os.path.join(CODE_DIR, "acorn_counter_run")
DATASET_DIR = os.path.join(CODE_DIR, "yolo_acorn_dataset_v2")
DEPLOY_DIR  = os.path.join(CODE_DIR, "deploy")   # copy these into the repo

RESUME = "auto"   # resume if a previous last.pt exists; False = clean restart
SWEEP_ONLY = True 
MODEL_VARIANT = "yolov8.pt"  # or "yolov8n.pt" for a smaller/faster model

BOX_SIZE = 32
TILE_SIZE = 640          # MUST stay 640 — the browser is hard-wired to 640
TILE_STRIDE = 576
DEDUP_THRESHOLD = 15
EPOCHS = 150
BATCH = 8
PATIENCE = 40
SEED = 42
DEVICE = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")
CONF_SWEEP = [0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15, 0.20, 0.25]
INFER_IOU = 0.40

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DEPLOY_DIR, exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
Image.MAX_IMAGE_PIXELS = None
LAST_PT = os.path.join(OUT_DIR, "train", "weights", "last.pt")
BEST_PT = os.path.join(OUT_DIR, "train", "weights", "best.pt")


def dedup_points(points, threshold=15):
    if len(points) <= 1:
        return points
    keep = [True] * len(points)
    for i in range(len(points)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(points)):
            if keep[j] and np.linalg.norm(points[i] - points[j]) < threshold:
                keep[j] = False
    return points[keep]


def load_annotations():
    samples, missing = [], []
    for jp in sorted(glob.glob(os.path.join(JSON_DIR, "*.json"))):
        for entry in json.load(open(jp)):
            fname = entry["filename"]
            img_path = os.path.join(IMG_DIR, fname)
            if not os.path.exists(img_path):
                hits = glob.glob(os.path.join(IMG_DIR, "**", fname), recursive=True)
                if hits:
                    img_path = hits[0]
                else:
                    missing.append(fname); continue
            pts = dedup_points(np.array(entry["points"], dtype=np.float32), DEDUP_THRESHOLD)
            samples.append({"filename": fname, "image_path": img_path,
                            "points": pts, "count": int(len(pts))})
    if missing:
        print(f"  WARNING: {len(missing)} labelled images not found on disk "
              f"(first few: {missing[:3]})")
    return samples


def split_samples(samples):
    counts = np.array([s["count"] for s in samples])
    bins = np.digitize(counts, [10, 50, 150, 400])
    try:
        return train_test_split(samples, test_size=0.2, random_state=SEED, stratify=bins)
    except ValueError:
        return train_test_split(samples, test_size=0.2, random_state=SEED)


def point_to_yolo_box(x, y, left, top, ts, bs):
    half = bs / 2.0
    x1 = max(0.0, (x - half) - left); y1 = max(0.0, (y - half) - top)
    x2 = min(float(ts), (x + half) - left); y2 = min(float(ts), (y + half) - top)
    if x2 - x1 < bs * 0.5 or y2 - y1 < bs * 0.5:
        return None
    return (f"0 {((x1+x2)/2/ts):.6f} {((y1+y2)/2/ts):.6f} "
            f"{((x2-x1)/ts):.6f} {((y2-y1)/ts):.6f}")


def build_split(samples, split):
    img_out = os.path.join(DATASET_DIR, "images", split)
    lbl_out = os.path.join(DATASET_DIR, "labels", split)
    os.makedirs(img_out, exist_ok=True); os.makedirs(lbl_out, exist_ok=True)
    n_tiles = n_boxes = 0
    for s in tqdm(samples, desc=f"Tiling {split}"):
        img = Image.open(s["image_path"]).convert("RGB")
        W, H = img.size; pts = s["points"]; base = os.path.splitext(s["filename"])[0]
        tops  = list(range(0, max(H - TILE_SIZE, 0) + 1, TILE_STRIDE))
        lefts = list(range(0, max(W - TILE_SIZE, 0) + 1, TILE_STRIDE))
        if not tops  or tops[-1]  + TILE_SIZE < H: tops.append(max(0, H - TILE_SIZE))
        if not lefts or lefts[-1] + TILE_SIZE < W: lefts.append(max(0, W - TILE_SIZE))
        for top in tops:
            for left in lefts:
                tile = img.crop((left, top, left + TILE_SIZE, top + TILE_SIZE))
                labels = []
                if len(pts):
                    m = ((pts[:,0] >= left - BOX_SIZE/2) & (pts[:,0] < left + TILE_SIZE + BOX_SIZE/2) &
                         (pts[:,1] >= top  - BOX_SIZE/2) & (pts[:,1] < top  + TILE_SIZE + BOX_SIZE/2))
                    for x, y in pts[m]:
                        lbl = point_to_yolo_box(x, y, left, top, TILE_SIZE, BOX_SIZE)
                        if lbl: labels.append(lbl)
                name = f"{base}_l{left}_t{top}"
                tile.save(os.path.join(img_out, name + ".jpg"), quality=90)
                open(os.path.join(lbl_out, name + ".txt"), "w").write("\n".join(labels))
                n_tiles += 1; n_boxes += len(labels)
    print(f"  {split}: {n_tiles} tiles, {n_boxes} acorn boxes")


def write_yaml():
    p = os.path.join(DATASET_DIR, "data.yaml")
    open(p, "w").write(
        f"path: {DATASET_DIR.replace(os.sep,'/')}\n"
        "train: images/train\nval: images/val\nnc: 1\nnames: ['acorn']\n")
    return p


def count_image(model, img_path, conf):
    img = Image.open(img_path).convert("RGB"); W, H = img.size
    tops  = list(range(0, max(H - TILE_SIZE, 0) + 1, TILE_STRIDE))
    lefts = list(range(0, max(W - TILE_SIZE, 0) + 1, TILE_STRIDE))
    if not tops  or tops[-1]  + TILE_SIZE < H: tops.append(max(0, H - TILE_SIZE))
    if not lefts or lefts[-1] + TILE_SIZE < W: lefts.append(max(0, W - TILE_SIZE))
    boxes = []
    for top in tops:
        for left in lefts:
            tile = img.crop((left, top, left + TILE_SIZE, top + TILE_SIZE))
            r = model.predict(tile, conf=conf, iou=INFER_IOU, imgsz=TILE_SIZE,
                              verbose=False, device=DEVICE)
            for b in r[0].boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                boxes.append([x1+left, y1+top, x2+left, y2+top, float(b.conf[0])])
    if not boxes:
        return 0
    a = np.array(boxes, dtype=np.float32)
    keep = nms(torch.from_numpy(a[:,:4]), torch.from_numpy(a[:,4]), INFER_IOU).numpy()
    return int(len(keep))


def metrics(pred, gt):
    pred, gt = np.array(pred, float), np.array(gt, float)
    err = pred - gt
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err)/np.maximum(gt,1))*100)
    r = float(np.corrcoef(gt, pred)[0,1]) if len(gt) > 1 and np.std(pred) > 0 else 0.0
    return mae, mape, float(np.mean(err)), r


def main():
    print(f"Device: {DEVICE}   Model: {MODEL_VARIANT}   "
          f"Resume: {RESUME}   SweepOnly: {SWEEP_ONLY}")

    samples = load_annotations()
    if len(samples) < 8:
        raise RuntimeError(f"Only {len(samples)} labelled images found on disk. "
                           f"Check IMG_DIR / JSON_DIR paths.")
    counts = np.array([s["count"] for s in samples])
    print(f"Loaded {len(samples)} images | counts min={counts.min()} "
          f"max={counts.max()} mean={counts.mean():.0f}")

    tr, va = split_samples(samples)          # deterministic, cheap, every run
    print(f"Train {len(tr)}  Val {len(va)}")

    resuming = (RESUME is True or RESUME == "auto") and os.path.exists(LAST_PT)

    if SWEEP_ONLY:
        if not os.path.exists(BEST_PT):
            raise RuntimeError(
                f"SWEEP_ONLY=True but no trained model at:\n  {BEST_PT}\n"
                f"Set SWEEP_ONLY=False to train first.")
        print(f"\nSWEEP_ONLY — skipping training, using {BEST_PT}")
    elif resuming:
        print(f"\nResuming from {LAST_PT} (dataset already tiled, not rebuilding).")
        model = YOLO(LAST_PT)
        model.train(resume=True)
    else:
        if os.path.exists(DATASET_DIR):
            shutil.rmtree(DATASET_DIR)
        build_split(tr, "train"); build_split(va, "val")
        yaml = write_yaml()
        model = YOLO(MODEL_VARIANT)
        model.train(
            data=yaml, epochs=EPOCHS, imgsz=TILE_SIZE, batch=BATCH,
            workers=0, device=DEVICE, project=OUT_DIR, name="train", exist_ok=True,
            patience=PATIENCE, seed=SEED, plots=True,
            fliplr=0.5, flipud=0.5, degrees=0.0, shear=0.0, perspective=0.0,
            translate=0.1, scale=0.3, mosaic=1.0, close_mosaic=15, mixup=0.0,
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        )

    # -- Sweep confidence on val. Select on MAE, NOT |bias|: mean bias lets
    #    over-counts on sparse trees cancel under-counts on dense ones, which
    #    is exactly how conf=0.15 got picked last time.
    print("\nConfidence sweep (val) — selecting on MAE:")
    best = YOLO(BEST_PT)
    gt = [s["count"] for s in va]
    results = {}
    for conf in CONF_SWEEP:
        preds = [count_image(best, s["image_path"], conf) for s in va]
        mae, mape, bias, r = metrics(preds, gt)
        results[conf] = (mae, mape, bias, r)
        print(f"  conf={conf:.2f}  MAE={mae:6.1f}  MAPE={mape:5.1f}%  "
              f"bias={bias:+6.1f}  r={r:.3f}")

    best_conf = min(results, key=lambda c: results[c][0])      # [0] = MAE
    mae, mape, bias, r = results[best_conf]

    bias_conf = min(results, key=lambda c: abs(results[c][2]))
    if bias_conf != best_conf:
        print(f"  (note: min-|bias| would have picked {bias_conf:.2f} "
              f"with MAE={results[bias_conf][0]:.1f} — rejected, "
              f"errors cancel instead of shrinking)")

    print(f"  -> chosen conf={best_conf:.2f}: MAE={mae:.1f} "
          f"MAPE={mape:.1f}% bias={bias:+.1f} r={r:.3f}")

    if best_conf == min(CONF_SWEEP) or best_conf == max(CONF_SWEEP):
        print(f"  !! WARNING: best conf sits at the EDGE of CONF_SWEEP. "
              f"The true optimum may lie outside the grid — widen it and re-run.")

    # -- Export ONNX in the EXACT browser format: input 'images'[1,3,640,640],
    #    output 'output0'[1,5,8400], opset 13, NO baked-in NMS.
    print("\nExporting ONNX ...")
    onnx_path = best.export(format="onnx", imgsz=TILE_SIZE, opset=13, dynamic=False)
    shutil.copy(onnx_path, os.path.join(DEPLOY_DIR, "acorn_count.onnx"))

    config = {
        "acorn_count": {
            "conf_threshold": round(float(best_conf), 2),
            "nms_iou": INFER_IOU, "tile_size": TILE_SIZE, "tile_stride": TILE_STRIDE,
            "center_dedup_px": 0,
            "calibration": {"a": 1.0, "b": 0.0}, "use_calibration": False,
        },
        "acorn_type": {"classes": ["Heavy", "Medium", "Light"], "input_size": 224},
    }
    json.dump(config, open(os.path.join(DEPLOY_DIR, "config.json"), "w"), indent=2)

    print("\nDONE. Copy into the repo's public/models/:")
    print(f"   {os.path.join(DEPLOY_DIR, 'config.json')}   <- always")
    print(f"   {os.path.join(DEPLOY_DIR, 'acorn_count.onnx')}  "
          f"<- only if you retrained")
    print(f"Expected val (vs your labels): MAE~{mae:.0f}, r~{r:.2f}.")


if __name__ == "__main__":
    main()