from io import BytesIO
import base64

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from ultralytics.models.sam import SAM3SemanticPredictor
from ultralytics.utils.plotting import Annotator, colors

MODEL_ID = "IDEA-Research/grounding-dino-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="ROI Detector API", version="0.1.0")

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
model.eval()
sam3 = None


def get_sam3():
    global sam3
    if sam3 is None:
        sam3 = SAM3SemanticPredictor(
            overrides=dict(conf=0.25, task="segment", mode="predict", model="sam3.pt", half=torch.cuda.is_available())
        )
    return sam3



@app.get("/health")
def health() -> dict:
    return {"status": "ok", "device": DEVICE, "model": MODEL_ID}


@app.post("/detect-roi")
async def detect_roi(
    image: UploadFile = File(...),
    roi_query: str = Form(...),
    threshold: float = Form(0.25),
    text_threshold: float = Form(0.2),
    max_side: int = Form(640),
) -> dict:
    try:
        raw = await image.read()
        pil = Image.open(BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Arquivo enviado nao e uma imagem valida.") from exc

    w, h = pil.size
    scale = 1.0
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        pil = pil.resize((int(w * scale), int(h * scale)))
    ws, hs = pil.size
    text = roi_query.strip().lower()
    if not text.endswith("."):
        text = f"{text}."

    inputs = processor(images=pil, text=text, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        outputs = model(**inputs)

    result = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=threshold,
        text_threshold=text_threshold,
        target_sizes=[(hs, ws)],
    )[0]

    if len(result["boxes"]) == 0:
        return {"found": False, "roi_query": roi_query, "box": None}

    scores = result["scores"].tolist()
    boxes = result["boxes"].tolist()
    best_idx = max(range(len(scores)), key=lambda i: float(scores[i]))
    x1, y1, x2, y2 = [int(v / scale) for v in boxes[best_idx]]

    return {
        "found": True,
        "roi_query": roi_query,
        "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "score": float(scores[best_idx]),
    }


@app.post("/segment-in-box")
async def segment_in_box(
    image: UploadFile = File(...),
    x1: int = Form(...),
    y1: int = Form(...),
    x2: int = Form(...),
    y2: int = Form(...),
    target_query: str = Form(...),
) -> dict:
    try:
        raw = await image.read()
        pil = Image.open(BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Arquivo enviado nao e uma imagem valida.") from exc

    np_img = np.array(pil)
    full_bgr = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    h, w = full_bgr.shape[:2]

    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        raise HTTPException(status_code=422, detail="Box invalida.")

    crop = full_bgr[y1:y2, x1:x2]
    sam_model = get_sam3()
    sam_model.set_image(crop)
    sam_model.setup_model()
    masks, _ = sam_model.inference_features(sam_model.features, src_shape=crop.shape[:2], text=[target_query])

    full_masks = None
    crop_mask_png_base64 = None
    mask_png_base64 = None
    preview_png_base64 = None
    if masks is not None:
        masks_np = masks.cpu().numpy()
        full_masks = np.zeros((masks_np.shape[0], h, w), dtype=np.uint8)
        crop_masks = (masks_np > 0.5).astype(np.uint8)
        full_masks[:, y1:y2, x1:x2] = crop_masks

        crop_union = np.clip(crop_masks.max(axis=0) * 255, 0, 255).astype(np.uint8)
        ok, crop_mask_buf = cv2.imencode(".png", crop_union)
        if ok:
            crop_mask_png_base64 = base64.b64encode(crop_mask_buf.tobytes()).decode("utf-8")

        union_mask = np.clip(full_masks.max(axis=0) * 255, 0, 255).astype(np.uint8)  # aligned to original image
        ok, mask_buf = cv2.imencode(".png", union_mask)
        if ok:
            mask_png_base64 = base64.b64encode(mask_buf.tobytes()).decode("utf-8")

        preview = full_bgr.copy()
        ann = Annotator(preview, pil=False)
        ann.masks(full_masks, [colors(i, True) for i in range(len(full_masks))])
        preview = ann.result()
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 255), 2)
        ok, preview_buf = cv2.imencode(".png", preview)
        if ok:
            preview_png_base64 = base64.b64encode(preview_buf.tobytes()).decode("utf-8")

    return {
        "found": masks is not None,
        "target_query": target_query,
        "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},  # from grounding endpoint
        "mask_count": 0 if full_masks is None else int(full_masks.shape[0]),
        "crop_mask_png_base64": crop_mask_png_base64,
        "mask_png_base64": mask_png_base64,
        "preview_png_base64": preview_png_base64,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.grounding_api:app", host="0.0.0.0", port=8010, reload=False)
