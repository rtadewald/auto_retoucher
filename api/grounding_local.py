from pathlib import Path
import os

from PIL import Image, ImageDraw
from transformers import pipeline

_detector = None
MODEL_ID = os.getenv("GROUNDING_MODEL_ID", "IDEA-Research/grounding-dino-base")


def _get_detector():
    global _detector
    if _detector is None:
        _detector = pipeline(task="zero-shot-object-detection", 
        model=MODEL_ID)
    return _detector


def grounding_mark_by_query(image_path: str, query: str, out_path: str = "grounding_marks.png") -> list[tuple[int, int, int, int]]:
    p = Path(image_path)
    preds = _get_detector()(str(p), candidate_labels=[query], threshold=0.5)
    preds = sorted(preds, key=lambda x: float(x.get("score", 0.0)), reverse=True)
    boxes = [(int(x["box"]["xmin"]), int(x["box"]["ymin"]), int(x["box"]["xmax"]), int(x["box"]["ymax"])) for x in preds]
    with Image.open(p).convert("RGBA") as img:
        d = ImageDraw.Draw(img, "RGBA")
        for x1, y1, x2, y2 in boxes:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=(255, 0, 0, 220))
        img.convert("RGB").save(out_path)
    return boxes


def draw_box_from_result(image_path: str, boxes: list[tuple[int, int, int, int]], out_path: str = "grounding_boxed.png") -> None:
    with Image.open(image_path).convert("RGBA") as img:
        d = ImageDraw.Draw(img, "RGBA")
        for x1, y1, x2, y2 in boxes:
            d.rectangle((x1, y1, x2, y2), outline=(0, 255, 0, 255), width=3)
        img.convert("RGB").save(out_path)


if __name__ == "__main__":
    image_path = "image.png"
    query = "the right eye."
    out_path = "grounding_marks.png"

    b = grounding_mark_by_query(image_path, query, out_path)
    draw_box_from_result(image_path, b, "grounding_boxed.png")
    print(f"{len(b)} boxes -> grounding_marks.png / grounding_boxed.png")
