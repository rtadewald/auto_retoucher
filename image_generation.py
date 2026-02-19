from io import BytesIO
from pathlib import Path
from agno.agent import Agent, RunOutput  # noqa
from agno.media import Image
from agno.models.google import Gemini
from PIL import Image as PILImage
from dotenv import load_dotenv
load_dotenv()

# No system message should be provided (Gemini requires only the image)
agent = Agent(
    model=Gemini(
        id="gemini-2.0-flash-exp-image-generation",
        response_modalities=["Text", "Image"],
    )
)

# Print the response in the terminal
response = agent.run(
    "Can you add a Llama in the background of this image?",
    images=[Image(filepath="tmp/test_photo.png")],
)
image_path = Path(__file__).parent.joinpath("image.png")
with PILImage.open(image_path) as img:
    w, h = img.width, img.height

resp = agent.run(
    open("INSTRUCOES.md", "r").read(),
    images=[Image(filepath=image_path)],
)