import cv2
import numpy as np
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from ultralytics.models.sam import SAM3SemanticPredictor
from ultralytics.utils.plotting import Annotator, colors
import requests


def get_roi_box(api_url: str, image_path: str, roi_query: str):
    with open(image_path, "rb") as f:
        r = requests.post(
            f"{api_url}/detect-roi",
            files={"image": ("image.png", f, "image/png")},
            data={"roi_query": roi_query},
            timeout=120,
        )
    r.raise_for_status()
    payload = r.json()
    if not payload.get("found"):
        return None
    b = payload["box"]
    return b["x1"], b["y1"], b["x2"], b["y2"]

# uso
box = get_roi_box("http://127.0.0.1:8010", "image.png", "left arm")
print("ROI:", box)

if box is not None:
    x1, y1, x2, y2 = box
    full = cv2.imread("image.png")
    crop = full[y1:y2, x1:x2]
    crop_path = "_tmp_roi_crop.png"
    cv2.imwrite(crop_path, crop)







source = "image.png"
roi_query = "both eyes"
roi_query = "face"
target_query = "amassado no tecido no braço direito"
target_query = "right eye"
x1, y1, x2, y2 = detect_roi_with_grounding(source, roi_query)

full = cv2.imread(source)
crop = full[y1:y2, x1:x2]
crop_path = "_tmp_roi_crop.png"
crop_path = "image.png"
cv2.imwrite(crop_path, crop)

predictor = SAM3SemanticPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", model="sam3.pt", half=True))
predictor.set_image(crop_path)
predictor.setup_model()
masks, _ = predictor.inference_features(predictor.features, src_shape=crop.shape[:2], text=[target_query])

out = full.copy()
if masks is not None:
    masks_np = masks.cpu().numpy()
    full_masks = np.zeros((masks_np.shape[0], full.shape[0], full.shape[1]), dtype=np.uint8)
    full_masks[:, y1:y2, x1:x2] = (masks_np > 0.5).astype(np.uint8)
    annotator = Annotator(out, pil=False)
    annotator.masks(full_masks, [colors(i, True) for i in range(len(full_masks))])
    out = annotator.result()

cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
cv2.imwrite("sam3_roi_segmented.png", out)
print("Salvo em: sam3_roi_segmented.png")