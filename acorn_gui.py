"""
Acorn Counter — local browser GUI with model picker (legacy vs new)
==============================================================================
SETUP:
    source venv/bin/activate
    pip install gradio onnxruntime pillow numpy
RUN:
    python acorn_gui_web.py
    -> open the http://127.0.0.1:7860 link it prints.

Pick a model (Legacy / New), drag in any number of images, Run Count.
Each model uses its OWN config.json (threshold, tile size, etc.).
==============================================================================
"""
import os, json
import numpy as np
import onnxruntime as ort
from PIL import Image
import gradio as gr

Image.MAX_IMAGE_PIXELS = None

# ---- the two model choices -------------------------------------------------
BASE = "/Users/muttakibismoy/Acorn_Count/deploy"
MODELS = {
    "Legacy model": {
        "onnx":   os.path.join(BASE, "acorn_count_old.onnx"),
        "config": os.path.join(BASE, "config_old.json"),
    },
    "New model": {
        "onnx":   os.path.join(BASE, "acorn_count.onnx"),
        "config": os.path.join(BASE, "config.json"),
    },
}
DEFAULTS = {"conf_threshold": 0.25, "nms_iou": 0.4, "tile_size": 640,
            "tile_stride": 576, "center_dedup_px": 0}

# cache one session per model so switching back and forth is instant
_SESS = {}
def load_model(choice):
    m = MODELS[choice]
    cfg = dict(DEFAULTS)
    if os.path.exists(m["config"]):
        try: cfg.update(json.load(open(m["config"])).get("acorn_count", {}))
        except Exception: pass
    if choice not in _SESS:
        if not os.path.exists(m["onnx"]):
            raise FileNotFoundError(f"Model not found:\n{m['onnx']}")
        provs = ort.get_available_providers()
        pref = [p for p in ["CUDAExecutionProvider", "CoreMLExecutionProvider",
                            "CPUExecutionProvider"] if p in provs]
        _SESS[choice] = ort.InferenceSession(m["onnx"], providers=pref or None)
    return _SESS[choice], cfg


def nms(boxes, scores, thr):
    if len(boxes) == 0: return []
    x1,y1,x2,y2 = boxes[:,0],boxes[:,1],boxes[:,2],boxes[:,3]
    a=(x2-x1)*(y2-y1); order=scores.argsort()[::-1]; keep=[]
    while order.size > 0:
        i=order[0]; keep.append(i)
        xx1=np.maximum(x1[i],x1[order[1:]]); yy1=np.maximum(y1[i],y1[order[1:]])
        xx2=np.minimum(x2[i],x2[order[1:]]); yy2=np.minimum(y2[i],y2[order[1:]])
        w=np.maximum(0,xx2-xx1); h=np.maximum(0,yy2-yy1); inter=w*h
        iou=inter/(a[i]+a[order[1:]]-inter+1e-9)
        order=order[1:][iou<=thr]
    return keep


def center_dedup(boxes, scores, md):
    if md <= 0 or len(boxes) < 2: return list(range(len(boxes)))
    cx=(boxes[:,0]+boxes[:,2])/2; cy=(boxes[:,1]+boxes[:,3])/2
    order=scores.argsort()[::-1]; kept=[]; d2=md*md
    for i in order:
        if all((cx[i]-cx[k])**2+(cy[i]-cy[k])**2 >= d2 for k in kept): kept.append(i)
    return kept


def count_one(sess, cfg, path, conf):
    TILE=int(cfg["tile_size"]); STRIDE=int(cfg["tile_stride"])
    IOU=float(cfg["nms_iou"]); DEDUP=float(cfg.get("center_dedup_px",0) or 0)
    img = Image.open(path).convert("RGB"); W,H = img.size
    tops  = list(range(0, max(H-TILE,0)+1, STRIDE))
    lefts = list(range(0, max(W-TILE,0)+1, STRIDE))
    if not tops  or tops[-1]+TILE  < H: tops.append(max(0,H-TILE))
    if not lefts or lefts[-1]+TILE < W: lefts.append(max(0,W-TILE))
    name = sess.get_inputs()[0].name; allb=[]
    for t in tops:
        for l in lefts:
            tile = img.crop((l,t,l+TILE,t+TILE))
            if tile.size != (TILE,TILE):
                c=Image.new("RGB",(TILE,TILE)); c.paste(tile,(0,0)); tile=c
            x=np.transpose(np.asarray(tile,np.float32)/255.0,(2,0,1))[None]
            y=sess.run(None,{name:x})[0][0].T
            m=y[:,4]>=conf
            if m.any():
                d=y[m]; cx,cy,w,h,cc=d[:,0],d[:,1],d[:,2],d[:,3],d[:,4]
                allb.append(np.stack([cx-w/2+l,cy-h/2+t,cx+w/2+l,cy+h/2+t,cc],1))
    if not allb: return 0
    arr=np.concatenate(allb,0)
    keep=nms(arr[:,:4],arr[:,4],IOU); arr=arr[keep]
    return len(center_dedup(arr[:,:4],arr[:,4],DEDUP))


def on_model_change(choice):
    """When the user picks a model, load it and sync the slider to its conf."""
    try:
        _, cfg = load_model(choice)
    except Exception as e:
        return gr.update(), f"⚠️ {e}"
    return (gr.update(value=float(cfg["conf_threshold"])),
            f"**{choice}** loaded — conf={cfg['conf_threshold']}, "
            f"tile={cfg['tile_size']}, iou={cfg['nms_iou']}")


def run(choice, files, conf):
    if not choice:
        return [], "Choose a model first."
    if not files:
        return [], "Add some images first."
    try:
        sess, cfg = load_model(choice)
    except Exception as e:
        return [], f"⚠️ {e}"
    rows=[]; total=0
    for f in files:
        p = f.name if hasattr(f,"name") else f
        try:
            n=count_one(sess, cfg, p, conf); total+=n
        except Exception as e:
            n=f"ERR: {e}"
        rows.append([os.path.basename(p), n])
    avg = total/max(len(files),1)
    return rows, (f"**{choice}** · TOTAL: {total} acorns across "
                  f"{len(files)} image(s) · avg {avg:.0f}/image · conf={conf}")


with gr.Blocks(title="Acorn Counter — Demo") as demo:
    gr.Markdown("## 🌳 Acorn Counter — Demo\n"
                "Pick a model, drag in any number of drone images, then **Run Count**.")
    with gr.Row():
        choice = gr.Radio(list(MODELS.keys()), value="New model", label="Model")
        conf   = gr.Slider(0.02, 0.50, value=DEFAULTS["conf_threshold"],
                           step=0.01, label="Confidence threshold")
    info = gr.Markdown()
    files = gr.File(file_count="multiple", file_types=["image"], label="Images")
    btn = gr.Button("Run Count", variant="primary")
    out = gr.Dataframe(headers=["Image","Acorns"], label="Per-image counts", wrap=True)
    tot = gr.Markdown()

    choice.change(on_model_change, inputs=choice, outputs=[conf, info])
    demo.load(on_model_change, inputs=choice, outputs=[conf, info])
    btn.click(run, inputs=[choice, files, conf], outputs=[out, tot])

if __name__ == "__main__":
    demo.launch()