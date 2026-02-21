import requests
import base64

import cv2
import numpy as np


def detect_roi(api_url: str, image_path: str, roi_query: str):
    with open(image_path, "rb") as f:
        r = requests.post(
            f"{api_url}/detect-roi",
            files={"image": (image_path, f, "image/jpeg")},
            data={"roi_query": roi_query, "threshold": 0.25, "max_side": 640},
            timeout=300,
        )
    r.raise_for_status()
    return r.json()


def segment_in_box(api_url: str, image_path: str, box: dict, target_query: str):
    with open(image_path, "rb") as f:
        r = requests.post(
            f"{api_url}/segment-in-box",
            files={"image": (image_path, f, "image/jpeg")},
            data={
                "x1": box["x1"],
                "y1": box["y1"],
                "x2": box["x2"],
                "y2": box["y2"],
                "target_query": target_query,
            },
            timeout=180,
        )
    r.raise_for_status()
    return r.json()


img_path = "images/img1.jpeg"
# api_url = "http://192.168.0.2:8010"
api_url = "http://127.0.0.1:8010"

roi_payload = detect_roi(api_url, img_path, "left arm")
print("ROI:", roi_payload.get("box"))

# if not roi_payload.get("found"):
    # raise RuntimeError("Grounding nao encontrou ROI.")

payload = segment_in_box(api_url, img_path, roi_payload["box"], "wrinkle on fabric")

out = cv2.imread(img_path)
if payload.get("found") and payload.get("box"):
    b = payload["box"]
    x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)  # grounding box
    mask_b64 = payload.get("mask_png_base64")
    if mask_b64:
        mask = cv2.imdecode(np.frombuffer(base64.b64decode(mask_b64), np.uint8), cv2.IMREAD_GRAYSCALE)
        blue = np.zeros_like(out)
        blue[:, :, 0] = 255
        out = np.where(mask[..., None] > 0, cv2.addWeighted(out, 0.45, blue, 0.55, 0), out)

cv2.imwrite("sam3_roi_segmented.png", out)
print("Salvo em: sam3_roi_segmented.png")