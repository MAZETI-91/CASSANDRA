"""Generate crisp technical architecture diagrams for Benchmark B1 (Text -> Image) & B4."""

from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "datasets" / "images"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return _load_font(size)


def create_neural_network_diagram(out_path: Path) -> None:
    w, h = 960, 720
    img = Image.new("RGB", (w, h), "#F8FAFC")
    draw = ImageDraw.Draw(img)
    f_title = _load_bold_font(34)
    f_lbl = _load_bold_font(20)
    f_sub = _load_font(16)

    draw.text((w // 2, 36), "Deep Neural Network Architecture", fill="#0F172A", font=f_title, anchor="mm")
    draw.text((w // 2, 74), "Feedforward Multi-Layer Perceptron (Input -> Hidden Layers -> Output)", fill="#475569", font=f_sub, anchor="mm")

    layers = [
        ("Input Layer", "#2563EB", "#DBEAFE", 4, 150),
        ("Hidden Layer 1", "#0D9488", "#CCFBF1", 6, 380),
        ("Hidden Layer 2", "#7C3AED", "#EDE9FE", 5, 610),
        ("Output Layer", "#DC2626", "#FEE2E2", 3, 820),
    ]

    coords: list[list[tuple[int, int]]] = []
    for _name, _stroke, _fill, count, x in layers:
        ys = []
        top, bot = 165, 575
        step = (bot - top) / max(1, count - 1) if count > 1 else 0
        for i in range(count):
            y = int(top + i * step) if count > 1 else (top + bot) // 2
            ys.append((x, y))
        coords.append(ys)

    # Connections
    for li in range(len(coords) - 1):
        for x1, y1 in coords[li]:
            for x2, y2 in coords[li + 1]:
                draw.line((x1 + 26, y1, x2 - 26, y2), fill="#94A3B8", width=2)

    # Nodes & Labels
    for idx, (name, stroke, fill, _count, x) in enumerate(layers):
        for ni, (nx, ny) in enumerate(coords[idx]):
            r = 26
            draw.ellipse((nx - r, ny - r, nx + r, ny + r), fill=fill, outline=stroke, width=4)
            tag = f"x{ni+1}" if idx == 0 else (f"y{ni+1}" if idx == len(layers) - 1 else f"h{idx},{ni+1}")
            draw.text((nx, ny), tag, fill="#0F172A", font=f_sub, anchor="mm")
        draw.text((x, 640), name, fill=stroke, font=f_lbl, anchor="mm")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def create_rag_architecture_diagram(out_path: Path) -> None:
    w, h = 960, 720
    img = Image.new("RGB", (w, h), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    f_title = _load_bold_font(32)
    f_box = _load_bold_font(20)
    f_sub = _load_font(16)

    draw.text((w // 2, 42), "Local Hybrid RAG System Architecture", fill="#0F172A", font=f_title, anchor="mm")
    draw.text((w // 2, 78), "Lexical FTS5 + Vector Index + Reciprocal Rank Fusion -> Local LLM", fill="#475569", font=f_sub, anchor="mm")

    def box(x1: int, y1: int, x2: int, y2: int, fill: str, outline: str, title: str, subtitle: str) -> None:
        draw.rounded_rectangle((x1, y1, x2, y2), radius=16, fill=fill, outline=outline, width=3)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        draw.text((cx, cy - 12), title, fill="#0F172A", font=f_box, anchor="mm")
        draw.text((cx, cy + 16), subtitle, fill="#334155", font=f_sub, anchor="mm")

    def arrow(x1: int, y1: int, x2: int, y2: int) -> None:
        draw.line((x1, y1, x2, y2), fill="#334155", width=3)
        ang = math.atan2(y2 - y1, x2 - x1)
        ah = 12
        p1 = (x2 - ah * math.cos(ang - 0.45), y2 - ah * math.sin(ang - 0.45))
        p2 = (x2 - ah * math.cos(ang + 0.45), y2 - ah * math.sin(ang + 0.45))
        draw.polygon([(x2, y2), p1, p2], fill="#334155")

    box(310, 120, 650, 200, "#EFF6FF", "#2563EB", "User Query", "Text / Multimodal Input")
    box(80, 270, 420, 365, "#ECFDF5", "#059669", "SQLite FTS5 + Rust Lexical", "Exact Terms & Entity Recall")
    box(540, 270, 880, 365, "#F5F3FF", "#7C3AED", "sqlite-vec Vector Index", "768d Multimodal Semantic Search")
    box(250, 435, 710, 520, "#FFF7ED", "#EA580C", "RRF Fusion & Context Assembly", "Ownership Isolation + Revalidation")
    box(250, 585, 710, 670, "#FEF2F2", "#DC2626", "Local Qwen3.5-4B (llama.cpp)", "Grounded Response Generation")

    arrow(400, 200, 250, 270)
    arrow(560, 200, 710, 270)
    arrow(250, 365, 420, 435)
    arrow(710, 365, 540, 435)
    arrow(480, 520, 480, 585)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


if __name__ == "__main__":
    create_neural_network_diagram(OUT_DIR / "img_neural_net_diagram.png")
    create_rag_architecture_diagram(OUT_DIR / "img_rag_architecture.png")
    print("DIAGRAMS_GENERATED_OK")
