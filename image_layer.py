from math import hypot
from pathlib import Path

from agno.agent import Agent
from agno.media import Image
from agno.models.google import Gemini
from dotenv import load_dotenv
from PIL import Image as PILImage, ImageDraw
from pydantic import BaseModel, Field
from ultralytics import YOLO

load_dotenv()


class CorrecaoItem(BaseModel):
    descricao: str = Field(..., description="Correcao para Photoshop.")
    palavra_chave: str = Field(..., description="Keyword em ingles para localizar.")
    x_hint: float = Field(..., ge=0, le=1, description="Hint X normalizado 0..1.")
    y_hint: float = Field(..., ge=0, le=1, description="Hint Y normalizado 0..1.")


class CorrecaoImagem(BaseModel):
    correcoes: list[CorrecaoItem] = Field(default_factory=list, max_length=8)


def select_box(boxes, w: int, h: int, xh: float, yh: float):
    if boxes is None or len(boxes) == 0:
        return None
    img_area, diag = w * h, hypot(w, h)
    hx, hy, best, best_score = xh * w, yh * h, None, -1e9
    for i, xyxy in enumerate(boxes.xyxy.tolist()):
        x1, y1, x2, y2 = [int(v) for v in xyxy]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        area_ratio = (bw * bh) / img_area
        if area_ratio > 0.75:
            continue
        conf = float(boxes.conf[i]) if boxes.conf is not None else 0.5
        cx, cy = x1 + bw / 2, y1 + bh / 2
        dist = hypot(cx - hx, cy - hy) / diag
        score = conf - (area_ratio * 0.7) - (dist * 1.1)
        if score > best_score:
            best, best_score = (x1, y1, x2, y2), score
    return best


def detect_boxes(image_path: Path, keyword: str):
    try:
        yw = YOLO("yolov8s-world.pt")
        yw.set_classes([keyword])
        return yw.predict(source=str(image_path), conf=0.1, verbose=False)[0].boxes
    except Exception:
        ys = YOLO("yolov8s.pt")
        r = ys.predict(source=str(image_path), conf=0.15, verbose=False)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return b
        names, kw = r.names, keyword.lower().strip()
        aliases = {"cheek": "person", "eye": "person", "face": "person", "skin": "person", "lip": "person", "hair": "person"}
        target = next((v for k, v in aliases.items() if k in kw), kw)
        ids = [i for i, cls in enumerate(b.cls.tolist()) if target in names[int(cls)].lower()]
        return b[ids] if ids else b


image_path = Path(__file__).parent / "image.png"
with PILImage.open(image_path) as img:
    w, h = img.width, img.height

agent = Agent(model=Gemini(id="gemini-2.5-pro"), markdown=True, output_schema=CorrecaoImagem)
prompt = open("INSTRUCOES.md", "r").read().format(w=w, h=h) + "\nRetorne correcoes[] com descricao, palavra_chave, x_hint e y_hint."
resp = agent.run(prompt, images=[Image(filepath=image_path)])
parsed = resp.content if isinstance(resp.content, CorrecaoImagem) else CorrecaoImagem.model_validate(resp.content)
print(parsed)

out_path = image_path.with_name("image_marcada.png")
with PILImage.open(image_path).convert("RGBA") as img:
    d = ImageDraw.Draw(img, "RGBA")
    for c in parsed.correcoes:
        b = select_box(detect_boxes(image_path, c.palavra_chave), img.width, img.height, c.x_hint, c.y_hint)
        if b is None:
            cx, cy, s = int(c.x_hint * img.width), int(c.y_hint * img.height), int(min(img.width, img.height) * 0.16)
            b = (max(0, cx - s // 2), max(0, cy - s // 2), min(img.width, cx + s // 2), min(img.height, cy + s // 2))
        x1, y1, x2, y2 = b
        d.rectangle((x1, y1, x2, y2), outline=(255, 0, 0, 255), width=3)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=(255, 0, 0, 220))
        label = f"{c.palavra_chave}: {c.descricao[:90]}"
        tx, ty = max(8, min(x2 + 10, img.width - 500)), max(8, min(y1 - 24, img.height - 24))
        d.rectangle((tx - 4, ty - 2, tx + max(220, len(label) * 6), ty + 18), fill=(0, 0, 0, 170))
        d.text((tx, ty), label, fill=(255, 255, 255, 255))
    img.convert("RGB").save(out_path)
print(f"Salvo em: {out_path}")

