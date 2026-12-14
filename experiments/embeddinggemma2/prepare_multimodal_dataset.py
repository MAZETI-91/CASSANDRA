"""Download, normalize, and manifest the M6.1.1 real multimodal dataset (Images, Audio, Video).

Sources:
- B1 Images (8): 6 photorealistic benchmark photographs + 2 crisp architecture diagrams (local)
- B2 Audio (6): Real CC0 / Public Domain / CC-BY acoustic recordings from Wikimedia Commons,
  decoded and normalized to 16 kHz mono WAV (up to 8 seconds) via PyAV + soundfile
- B3 Video (6): Real CC-BY / CC-BY-SA short video clips from Wikimedia Commons,
  normalized to compact H.264 MP4 (up to 8 seconds, <= 480p) via PyAV
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import av
import numpy as np
import soundfile as sf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
RAW_DIR = DATA_DIR / "raw_media"
IMG_DIR = DATA_DIR / "images"
AUD_DIR = DATA_DIR / "audio"
VID_DIR = DATA_DIR / "video"
MANIFEST_PATH = DATA_DIR / "dataset_manifest.json"

UA = "CASSANDRA-M611-Benchmark/1.0 (https://github.com/local-research)"

AUDIO_SOURCES = [
    {
        "id": "aud_indonesian_speech",
        "filename": "aud_indonesian_speech.wav",
        "source_title": "File:Welcome to Wikipedia in Indonesian (ID).ogg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/1/1f/Welcome_to_Wikipedia_in_Indonesian_%28ID%29.ogg",
        "license": "CC BY-SA 4.0",
        "description": "Rekaman suara seseorang sedang berbicara dalam Bahasa Indonesia menyambut pembaca Wikipedia.",
        "max_sec": 10.0,
    },
    {
        "id": "aud_english_speech",
        "filename": "aud_english_speech.wav",
        "source_title": "File:Political philosophy - lead section.ogg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/8/81/Political_philosophy_-_lead_section.ogg",
        "license": "Public domain",
        "description": "Spoken English narration reading an introductory passage about political philosophy.",
        "max_sec": 8.0,
    },
    {
        "id": "aud_heavy_rain",
        "filename": "aud_heavy_rain.wav",
        "source_title": "File:Heavy rain in Glenshaw, PA.ogg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/c/cb/Heavy_rain_in_Glenshaw%2C_PA.ogg",
        "license": "CC BY-SA 3.0",
        "description": "Suara hujan deras turun terus-menerus di luar ruangan.",
        "max_sec": 8.0,
    },
    {
        "id": "aud_keyboard_typing",
        "filename": "aud_keyboard_typing.wav",
        "source_title": "File:Typing - Model M 1986.ogg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/0a/Typing_-_Model_M_1986.ogg",
        "license": "CC0",
        "description": "Suara tombol keyboard mekanikal komputer sedang diketik cepat.",
        "max_sec": 8.0,
    },
    {
        "id": "aud_piano_music",
        "filename": "aud_piano_music.wav",
        "source_title": "File:299 - Czerny's Etude for classroom and life.ogg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/2/2f/299_-_Czerny%27s_Etude_for_classroom_and_life.ogg",
        "license": "CC BY-SA 4.0",
        "description": "Alunan musik piano solo klasik yang dimainkan cepat.",
        "max_sec": 8.0,
    },
    {
        "id": "aud_dog_barking",
        "filename": "aud_dog_barking.wav",
        "source_title": "File:Barking of a dog.ogg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/a/a2/Barking_of_a_dog.ogg",
        "license": "CC BY-SA 3.0",
        "description": "Suara gonggongan anjing di lingkungan terbuka.",
        "max_sec": 8.0,
    },
]

VIDEO_SOURCES = [
    {
        "id": "vid_cooking",
        "filename": "vid_cooking.mp4",
        "source_title": "File:Rice Cooking on a gas stove.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/f/f0/Rice_Cooking_on_a_gas_stove.webm",
        "license": "CC BY-SA 4.0",
        "description": "Video proses memasak di atas kompor gas di dapur.",
        "max_sec": 7.0,
    },
    {
        "id": "vid_robot_demo",
        "filename": "vid_robot_demo.mp4",
        "source_title": "File:Robot package handling.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/2/22/Robot_package_handling.webm",
        "license": "CC BY 3.0",
        "description": "Video demonstrasi robot otomatis memindahkan dan menangani paket.",
        "max_sec": 7.0,
    },
    {
        "id": "vid_running",
        "filename": "vid_running.mp4",
        "source_title": "File:Jogging - near arakawa river - tokyo japan - 2022 may 3.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/1/1b/Jogging_-_near_arakawa_river_-_tokyo_japan_-_2022_may_3.webm",
        "license": "CC BY 4.0",
        "description": "Video seseorang sedang berlari jogging di jalur tepi sungai.",
        "max_sec": 7.0,
    },
    {
        "id": "vid_ocean_waves",
        "filename": "vid_ocean_waves.mp4",
        "source_title": "File:Waves at Hikkaduwa beach, Sri Lanka.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/1/16/Waves_at_Hikkaduwa_beach%2C_Sri_Lanka.webm",
        "license": "CC BY-SA 4.0",
        "description": "Video deburan ombak laut di pantai berpasir.",
        "max_sec": 7.0,
    },
    {
        "id": "vid_city_traffic",
        "filename": "vid_city_traffic.mp4",
        "source_title": "File:Cars turning left against Walk signal, Northern Boulevard at 33rd Street, Queens, New York.webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/7/7e/Cars_turning_left_against_Walk_signal%2C_Northern_Boulevard_at_33rd_Street%2C_Queens%2C_New_York.webm",
        "license": "CC BY-SA 4.0",
        "description": "Video lalu lintas mobil berbelok di persimpangan jalan kota.",
        "max_sec": 7.0,
    },
    {
        "id": "vid_keyboard_typing",
        "filename": "vid_keyboard_typing.mp4",
        "source_title": "File:Clavier avec disposition dvorak canadien français - 570 CPM moyen.ogv",
        "url": "https://upload.wikimedia.org/wikipedia/commons/9/96/Clavier_avec_disposition_dvorak_canadien_fran%C3%A7ais_-_570_CPM_moyen.ogv",
        "license": "CC BY-SA 3.0",
        "description": "Video tangan seseorang sedang mengetik cepat pada keyboard komputer.",
        "max_sec": 7.0,
    },
]

IMAGE_SPECS = [
    {
        "id": "img_laptop_typing",
        "filename": "img_laptop_typing.jpg",
        "source_title": "Synthetic local benchmark photo (Nano Banana)",
        "license": "Local benchmark fixture",
        "description": "Foto tangan seseorang sedang mengetik kode pemrograman di keyboard laptop di atas meja kayu.",
    },
    {
        "id": "img_neural_net_diagram",
        "filename": "img_neural_net_diagram.png",
        "source_title": "Programmatic Pillow diagram (generate_diagrams.py)",
        "license": "Local benchmark fixture",
        "description": "Diagram teknis arsitektur deep neural network dengan input layer, hidden layers, dan output layer.",
    },
    {
        "id": "img_university_building",
        "filename": "img_university_building.jpg",
        "source_title": "Synthetic local benchmark photo (Nano Banana)",
        "license": "Local benchmark fixture",
        "description": "Foto gedung kampus universitas modern siang hari dengan pepohonan dan mahasiswa berjalan.",
    },
    {
        "id": "img_soccer_match",
        "filename": "img_soccer_match.jpg",
        "source_title": "Synthetic local benchmark photo (Nano Banana)",
        "license": "Local benchmark fixture",
        "description": "Foto aksi beberapa orang sedang bermain sepak bola dan menendang bola di lapangan rumput hijau.",
    },
    {
        "id": "img_coffee_pour_over",
        "filename": "img_coffee_pour_over.jpg",
        "source_title": "Synthetic local benchmark photo (Nano Banana)",
        "license": "Local benchmark fixture",
        "description": "Foto close-up menyeduh kopi manual brew pour-over V60 dengan teko leher angsa.",
    },
    {
        "id": "img_cooking_wok",
        "filename": "img_cooking_wok.jpg",
        "source_title": "Synthetic local benchmark photo (Nano Banana)",
        "license": "Local benchmark fixture",
        "description": "Foto seseorang sedang memasak tumis sayuran dalam wajan panas di atas kompor dapur.",
    },
    {
        "id": "img_robot_lab",
        "filename": "img_robot_lab.jpg",
        "source_title": "Synthetic local benchmark photo (Nano Banana)",
        "license": "Local benchmark fixture",
        "description": "Foto lengan robot mekanis dan prototipe robot beroda di meja laboratorium teknik elektro.",
    },
    {
        "id": "img_rag_architecture",
        "filename": "img_rag_architecture.png",
        "source_title": "Programmatic Pillow diagram (generate_diagrams.py)",
        "license": "Local benchmark fixture",
        "description": "Diagram blok arsitektur Local Hybrid RAG dengan SQLite FTS5, vector index, RRF fusion, dan Qwen LLM.",
    },
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return
    for attempt in range(1, 5):
        res = subprocess.run(
            [
                "curl.exe",
                "-fSL",
                "-A",
                UA,
                "--retry",
                "3",
                "--connect-timeout",
                "25",
                "-o",
                str(dest),
                url,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and dest.exists() and dest.stat().st_size > 1024:
            return
        print(f"  retry {attempt}/4 for {dest.name}: rc={res.returncode} err={res.stderr.strip()[-120:]}", flush=True)
        time.sleep(2 * attempt)
    raise RuntimeError(f"Failed downloading {url}")


def _transcode_audio_16k_wav(raw_path: Path, out_wav: Path, max_sec: float) -> dict[str, Any]:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    target_sr = 16000
    resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
    chunks: list[np.ndarray] = []
    max_samples = int(max_sec * target_sr)
    total_samples = 0

    with av.open(str(raw_path)) as container:
        for frame in container.decode(audio=0):
            for rframe in resampler.resample(frame):
                arr = rframe.to_ndarray().reshape(-1).astype(np.float32)
                chunks.append(arr)
                total_samples += arr.size
            if total_samples >= max_samples:
                break
        for rframe in resampler.resample(None):
            arr = rframe.to_ndarray().reshape(-1).astype(np.float32)
            chunks.append(arr)
            total_samples += arr.size

    if not chunks:
        raise RuntimeError(f"Decoded 0 audio samples from {raw_path}")
    waveform = np.concatenate(chunks)[:max_samples]
    sf.write(str(out_wav), waveform, target_sr, subtype="PCM_16")
    return {
        "sample_rate": target_sr,
        "channels": 1,
        "duration_sec": round(len(waveform) / target_sr, 2),
        "size_kb": round(out_wav.stat().st_size / 1024, 1),
        "sha256": _sha256(out_wav),
    }


def _transcode_video_mp4(raw_path: Path, out_mp4: Path, max_sec: float) -> dict[str, Any]:
    """Extract clean frames from WebM/OGV and re-encode to compact standard H.264 MP4 (<= 480p, <= max_sec)."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    target_fps = 12
    max_frames = int(max_sec * target_fps)

    with av.open(str(raw_path)) as in_container:
        in_stream = in_container.streams.video[0]
        src_w, src_h = in_stream.width, in_stream.height
        scale = min(1.0, 480.0 / max(src_w, src_h))
        out_w = max(64, int(round(src_w * scale / 2) * 2))
        out_h = max(64, int(round(src_h * scale / 2) * 2))

        src_fps = float(in_stream.average_rate or 24)
        stride = max(1, int(round(src_fps / target_fps)))

        with av.open(str(out_mp4), mode="w") as out_container:
            out_stream = out_container.add_stream("libx264", rate=target_fps)
            out_stream.width = out_w
            out_stream.height = out_h
            out_stream.pix_fmt = "yuv420p"
            out_stream.options = {"crf": "26", "preset": "veryfast"}

            written = 0
            for idx, frame in enumerate(in_container.decode(video=0)):
                if idx % stride != 0:
                    continue
                rgb = frame.to_image().convert("RGB").resize((out_w, out_h), Image.Resampling.BILINEAR)
                vframe = av.VideoFrame.from_image(rgb)
                for pkt in out_stream.encode(vframe):
                    out_container.mux(pkt)
                written += 1
                if written >= max_frames:
                    break
            for pkt in out_stream.encode():
                out_container.mux(pkt)

    return {
        "width": out_w,
        "height": out_h,
        "fps": target_fps,
        "frames": written,
        "duration_sec": round(written / target_fps, 2),
        "size_kb": round(out_mp4.stat().st_size / 1024, 1),
        "sha256": _sha256(out_mp4),
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    AUD_DIR.mkdir(parents=True, exist_ok=True)
    VID_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {"images": [], "audio": [], "video": []}

    print("=== Verifying B1 Images (8) ===", flush=True)
    for spec in IMAGE_SPECS:
        p = IMG_DIR / spec["filename"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing image fixture: {p}")
        with Image.open(p) as im:
            w, h = im.size
        manifest["images"].append({
            **spec,
            "path": str(p.relative_to(BASE_DIR)).replace("\\", "/"),
            "width": w,
            "height": h,
            "size_kb": round(p.stat().st_size / 1024, 1),
            "sha256": _sha256(p),
        })
        print(f"  OK {spec['id']}: {w}x{h} ({p.stat().st_size/1024:.1f} KB)", flush=True)

    print("\n=== Downloading & Normalizing B2 Audio (6) ===", flush=True)
    for spec in AUDIO_SOURCES:
        ext = Path(spec["url"]).suffix or ".ogg"
        raw_p = RAW_DIR / f"{spec['id']}{ext}"
        out_p = AUD_DIR / spec["filename"]
        print(f"  Fetching {spec['id']} ({spec['source_title']})...", flush=True)
        _download_file(spec["url"], raw_p)
        meta = _transcode_audio_16k_wav(raw_p, out_p, max_sec=spec["max_sec"])
        manifest["audio"].append({
            **spec,
            "path": str(out_p.relative_to(BASE_DIR)).replace("\\", "/"),
            **meta,
        })
        print(f"  OK {spec['id']}: {meta['duration_sec']}s @ 16kHz ({meta['size_kb']} KB)", flush=True)

    print("\n=== Downloading & Normalizing B3 Video (6) ===", flush=True)
    for spec in VIDEO_SOURCES:
        ext = Path(spec["url"]).suffix or ".webm"
        raw_p = RAW_DIR / f"{spec['id']}{ext}"
        out_p = VID_DIR / spec["filename"]
        print(f"  Fetching {spec['id']} ({spec['source_title']})...", flush=True)
        _download_file(spec["url"], raw_p)
        meta = _transcode_video_mp4(raw_p, out_p, max_sec=spec["max_sec"])
        manifest["video"].append({
            **spec,
            "path": str(out_p.relative_to(BASE_DIR)).replace("\\", "/"),
            **meta,
        })
        print(f"  OK {spec['id']}: {meta['width']}x{meta['height']} {meta['duration_sec']}s ({meta['size_kb']} KB)", flush=True)

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDATASET_MANIFEST_SAVED: {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()
