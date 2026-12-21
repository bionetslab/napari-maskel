"""Make the stage indicator's icon from the maskel logo.

    uv run --no-project --with pillow --with numpy python scripts/make_biceps_icon.py

Takes the arm (embedded as an image in docs/assets/logo-icon.svg) and writes
its silhouette in the logo text's pink, cropped and 64 px high, to
napari_maskel/resources/biceps.png. Pink stays visible when small, on
napari's dark and light themes alike.
"""

import base64
import io
import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SVG = ROOT / "docs" / "assets" / "logo-icon.svg"
OUT = ROOT / "napari_maskel" / "resources" / "biceps.png"
PINK = (205, 83, 161)  # #CD53A1, the "MaSkel" text
HEIGHT = 64


def main() -> None:
    svg = SVG.read_text(encoding="utf-8")
    data = re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", svg).group(1)
    arm = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGBA")
    alpha = np.asarray(arm)[..., 3]
    icon = np.zeros((*alpha.shape, 4), np.uint8)
    icon[..., :3] = PINK
    icon[..., 3] = alpha
    image = Image.fromarray(icon, "RGBA")
    image = image.crop(image.getbbox())
    width = round(image.width * HEIGHT / image.height)
    image.resize((width, HEIGHT), Image.LANCZOS).save(OUT, optimize=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
