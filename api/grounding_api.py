from io import BytesIO

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL_ID = "IDEA-Research/grounding-dino-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="ROI Detector API", version="0.1.0")

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)



@app.post("/detect-roi")
async def detect_roi(
    image: UploadFile = File(...),
    roi_query: str = Form(...),
    threshold: float = Form(0.25),
    text_threshold: float = Form(0.2),
) -> dict:
    try:
        raw = await image.read()
        pil = Image.open(BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Arquivo enviado nao e uma imagem valida.") from exc

    w, h = pil.size
    text = roi_query.strip().lower()
    if not text.endswith("."):
        text = f"{text}."

    inputs = processor(images=pil, text=text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs)

    result = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=threshold,
        text_threshold=text_threshold,
        target_sizes=[(h, w)],
    )[0]

    if len(result["boxes"]) == 0:
        return {"found": False, "roi_query": roi_query, "box": None}

    scores = result["scores"].tolist()
    boxes = result["boxes"].tolist()
    best_idx = max(range(len(scores)), key=lambda i: float(scores[i]))
    x1, y1, x2, y2 = [int(v) for v in boxes[best_idx]]

    return {
        "found": True,
        "roi_query": roi_query,
        "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "score": float(scores[best_idx]),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("roi_api:app", host="0.0.0.0", port=8010, reload=True)
