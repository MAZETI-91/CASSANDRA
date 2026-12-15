"""Generate deterministic, high-contrast vision benchmark fixtures for M-Runtime comparison.

Creates three reproducible PNG fixtures under `scripts/benchmarks/fixtures/` so every
multimodal model (Qwen3.5-4B, Gemma 4 E4B, etc.) is evaluated on identical images:
  1. `fixture_ui_screenshot.png` (960x540) — Desktop dashboard screenshot understanding
  2. `fixture_ocr_receipt.png`   (720x520) — Exact alphanumeric OCR & text extraction
  3. `fixture_visual_chart.png`  (840x520) — Bar chart visual reasoning with threshold math
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\consolab.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\consola.ttf"]
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_ui_screenshot(out_path: Path) -> None:
    img = Image.new("RGB", (960, 540), "#0F172A")
    d = ImageDraw.Draw(img)
    f_title = _load_font(28, bold=True)
    f_h2 = _load_font(20, bold=True)
    f_body = _load_font(18, bold=False)
    f_big = _load_font(26, bold=True)

    # Top bar
    d.rectangle([0, 0, 960, 68], fill="#1E293B")
    d.text((28, 18), "CASSANDRA Runtime Monitor", fill="#F8FAFC", font=f_title)
    d.rounded_rectangle([800, 16, 932, 52], radius=10, fill="#16A34A")
    d.text((828, 22), "ONLINE", fill="#FFFFFF", font=f_h2)

    # Three KPI cards
    cards = [
        ("Active Model", "Qwen3.5-4B Q4_K_M", "Backend: llama.cpp CUDA"),
        ("GPU Device", "RTX 3050 6GB", "Offload: 33 / 33 layers"),
        ("VRAM Usage", "3,641 / 6,144 MiB", "Free: 2,503 MiB"),
    ]
    for i, (k, v, sub) in enumerate(cards):
        x0 = 28 + i * 308
        d.rounded_rectangle([x0, 96, x0 + 288, 240], radius=12, fill="#1E293B", outline="#334155", width=2)
        d.text((x0 + 18, 114), k, fill="#94A3B8", font=f_body)
        d.text((x0 + 18, 148), v, fill="#38BDF8", font=f_big if i > 0 else f_h2)
        d.text((x0 + 18, 198), sub, fill="#CBD5E1", font=f_body)

    # System metrics panel
    d.rounded_rectangle([28, 266, 932, 396], radius=12, fill="#1E293B", outline="#334155", width=2)
    d.text((46, 282), "Session Telemetry", fill="#F8FAFC", font=f_h2)
    d.text((46, 318), "Context Length: 4096 tokens   |   Avg Speed: 34.2 tok/s   |   Exa Web: OFF", fill="#E2E8F0", font=f_body)
    d.text((46, 352), "Personal Memory DB: cassandra.db (OK)   |   RAG Index: sqlite-vec (Ready)", fill="#CBD5E1", font=f_body)

    # Amber warning banner
    d.rounded_rectangle([28, 424, 932, 504], radius=12, fill="#78350F", outline="#F59E0B", width=2)
    d.text((48, 448), "PERINGATAN: RAM headroom rendah — 1.4 GB tersedia dari 12 GB", fill="#FEF3C7", font=f_h2)

    img.save(out_path, format="PNG")


def build_ocr_receipt(out_path: Path) -> None:
    img = Image.new("RGB", (720, 520), "#FFFFFF")
    d = ImageDraw.Draw(img)
    f_title = _load_font(28, bold=True)
    f_h2 = _load_font(20, bold=True)
    f_body = _load_font(20, bold=False)

    d.rectangle([20, 20, 700, 500], outline="#1E293B", width=3)
    d.text((44, 40), "TOKO TEKNOLOGI NUSANTARA", fill="#0F172A", font=f_title)
    d.line([44, 82, 676, 82], fill="#475569", width=2)

    d.text((44, 102), "Nomor Invoice : INV-2026-0482", fill="#0F172A", font=f_h2)
    d.text((44, 136), "Tanggal       : 14 Desember 2026", fill="#0F172A", font=f_body)
    d.line([44, 178, 676, 178], fill="#CBD5E1", width=2)

    d.text((44, 198), "Item 1 : Kabel USB-C 2m", fill="#0F172A", font=f_body)
    d.text((490, 198), "Rp 85.000", fill="#0F172A", font=f_h2)

    d.text((44, 240), "Item 2 : Stand Laptop Aluminium", fill="#0F172A", font=f_body)
    d.text((490, 240), "Rp 195.000", fill="#0F172A", font=f_h2)

    d.line([44, 294, 676, 294], fill="#1E293B", width=2)
    d.text((44, 314), "Total Bayar", fill="#0F172A", font=f_title)
    d.text((470, 314), "Rp 280.000", fill="#B91C1C", font=f_title)

    d.rounded_rectangle([44, 390, 676, 466], radius=10, fill="#F1F5F9", outline="#64748B", width=2)
    d.text((64, 414), "Kode Verifikasi : X9K-47B", fill="#0F172A", font=f_title)

    img.save(out_path, format="PNG")


def build_visual_chart(out_path: Path) -> None:
    img = Image.new("RGB", (840, 520), "#FFFFFF")
    d = ImageDraw.Draw(img)
    f_title = _load_font(24, bold=True)
    f_h2 = _load_font(18, bold=True)
    f_body = _load_font(16, bold=False)

    d.text((40, 24), "Perbandingan Kecepatan Generasi Model (tokens/sec)", fill="#0F172A", font=f_title)

    # Axes
    left, right, top, bottom = 90, 780, 90, 430
    d.line([left, top, left, bottom], fill="#0F172A", width=3)
    d.line([left, bottom, right, bottom], fill="#0F172A", width=3)

    max_val = 60
    for tick in (0, 10, 20, 30, 40, 50, 60):
        y = int(bottom - (tick / max_val) * (bottom - top))
        d.line([left - 6, y, left, y], fill="#0F172A", width=2)
        d.line([left + 1, y, right, y], fill="#E2E8F0", width=1)
        d.text((44, y - 10), str(tick), fill="#334155", font=f_body)

    # Bars
    bars = [
        ("Alpha", 22, "#64748B"),
        ("Beta", 48, "#2563EB"),
        ("Gamma", 35, "#0D9488"),
        ("Delta", 19, "#94A3B8"),
    ]
    bar_w = 100
    gap = 65
    for idx, (label, val, color) in enumerate(bars):
        x0 = left + 55 + idx * (bar_w + gap)
        x1 = x0 + bar_w
        y0 = int(bottom - (val / max_val) * (bottom - top))
        d.rectangle([x0, y0, x1, bottom], fill=color, outline="#0F172A", width=2)
        d.text((x0 + 34, y0 - 26), str(val), fill="#0F172A", font=f_h2)
        d.text((x0 + 22, bottom + 14), label, fill="#0F172A", font=f_h2)

    # Dashed red threshold line at 30 tok/s
    y_thresh = int(bottom - (30 / max_val) * (bottom - top))
    for x in range(left, right, 16):
        d.line([x, y_thresh, min(x + 9, right), y_thresh], fill="#DC2626", width=3)
    d.rectangle([500, y_thresh - 34, 774, y_thresh - 6], fill="#FEE2E2", outline="#DC2626", width=2)
    d.text((512, y_thresh - 30), "Target Minimum (30 tok/s)", fill="#991B1B", font=f_body)

    img.save(out_path, format="PNG")


def ensure_fixtures() -> dict[str, Path]:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    p_ui = FIXTURES_DIR / "fixture_ui_screenshot.png"
    p_ocr = FIXTURES_DIR / "fixture_ocr_receipt.png"
    p_chart = FIXTURES_DIR / "fixture_visual_chart.png"
    build_ui_screenshot(p_ui)
    build_ocr_receipt(p_ocr)
    build_visual_chart(p_chart)
    return {
        "ui_screenshot": p_ui,
        "ocr_receipt": p_ocr,
        "visual_chart": p_chart,
    }


if __name__ == "__main__":
    created = ensure_fixtures()
    for k, p in created.items():
        print(f"{k}: {p} ({p.stat().st_size} bytes)")
