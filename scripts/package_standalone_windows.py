"""Package standalone Windows installations & Start Menu / Desktop shortcuts for CASSANDRA.

Installs:
1. CASSANDRA Desktop (Tauri 2) -> %LOCALAPPDATA%\\CASSANDRA\\CASSANDRA.exe
   + cassandra_launcher.json (resolves project root & .venv cleanly outside Antigravity)
   + Start Menu & Desktop shortcuts with custom CASSANDRA icon
2. CASSANDRA Resource Monitor (Tauri 2) -> %LOCALAPPDATA%\\CASSANDRA Resource Monitor\\CASSANDRA Resource Monitor.exe
   + cassandra_launcher.json (resolves data/runtime_pids.json cleanly)
   + Start Menu & Desktop shortcuts with custom Monitor icon
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _get_windows_known_folder(folder_name: str, fallback: Path) -> Path:
    """Resolve the true Windows Known Folder (handles OneDrive-redirected Desktop/Documents)."""
    res = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            f"[Environment]::GetFolderPath('{folder_name}')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    resolved = (res.stdout or "").strip()
    if resolved and Path(resolved).is_dir():
        return Path(resolved)
    return fallback


def _create_windows_shortcut(
    *,
    shortcut_path: Path,
    target_exe: Path,
    working_dir: Path,
    icon_path: Path,
    description: str,
) -> None:
    shortcut_path.parent.mkdir(parents=True, exist_ok=True)
    ps = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$sc = $ws.CreateShortcut('{str(shortcut_path)}'); "
        f"$sc.TargetPath = '{str(target_exe)}'; "
        f"$sc.WorkingDirectory = '{str(working_dir)}'; "
        f"$sc.IconLocation = '{str(icon_path)},0'; "
        f"$sc.Description = '{description}'; "
        "$sc.Save()"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed creating shortcut {shortcut_path}: {res.stderr.strip()}")


def install_app(
    *,
    exe_src: Path,
    icon_src: Path,
    install_dir: Path,
    exe_name: str,
    shortcut_name: str,
    description: str,
    create_desktop_shortcut: bool = True,
) -> dict[str, str]:
    if not exe_src.is_file():
        raise FileNotFoundError(f"Release binary not found: {exe_src}")

    install_dir.mkdir(parents=True, exist_ok=True)
    exe_dst = install_dir / exe_name
    icon_dst = install_dir / "app.ico"
    shutil.copy2(exe_src, exe_dst)
    if icon_src.is_file():
        shutil.copy2(icon_src, icon_dst)

    launcher_cfg = {
        "project_root": str(PROJECT_ROOT),
        "python_exe": str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"),
    }
    cfg_path = install_dir / "cassandra_launcher.json"
    cfg_path.write_text(json.dumps(launcher_cfg, indent=2), encoding="utf-8")

    # Also write portable mirror inside dist/windows/
    dist_dir = PROJECT_ROOT / "dist" / "windows" / install_dir.name
    dist_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exe_dst, dist_dir / exe_name)
    if icon_dst.is_file():
        shutil.copy2(icon_dst, dist_dir / "app.ico")
    (dist_dir / "cassandra_launcher.json").write_text(json.dumps(launcher_cfg, indent=2), encoding="utf-8")

    appdata = Path(os.environ.get("APPDATA", ""))
    userprofile = Path(os.environ.get("USERPROFILE", ""))
    programs_dir = _get_windows_known_folder(
        "Programs", appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    )
    desktop_dir = _get_windows_known_folder("Desktop", userprofile / "Desktop")
    start_menu_lnk = programs_dir / "CASSANDRA" / f"{shortcut_name}.lnk"
    desktop_lnk = desktop_dir / f"{shortcut_name}.lnk"

    icon_for_lnk = icon_dst if icon_dst.is_file() else exe_dst
    _create_windows_shortcut(
        shortcut_path=start_menu_lnk,
        target_exe=exe_dst,
        working_dir=install_dir,
        icon_path=icon_for_lnk,
        description=description,
    )
    out = {
        "exe": str(exe_dst),
        "dist_exe": str(dist_dir / exe_name),
        "launcher_config": str(cfg_path),
        "start_menu_shortcut": str(start_menu_lnk),
    }
    if create_desktop_shortcut and desktop_dir.is_dir():
        _create_windows_shortcut(
            shortcut_path=desktop_lnk,
            target_exe=exe_dst,
            working_dir=install_dir,
            icon_path=icon_for_lnk,
            description=description,
        )
        out["desktop_shortcut"] = str(desktop_lnk)
    return out


def main() -> int:
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    if not local_app.is_dir():
        raise RuntimeError("LOCALAPPDATA directory not found.")

    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    results: dict[str, dict[str, str]] = {}

    if target in ("all", "desktop"):
        exe_src = PROJECT_ROOT / "apps" / "desktop-tauri" / "src-tauri" / "target" / "release" / "cassandra-desktop.exe"
        dist_js = sorted((PROJECT_ROOT / "apps" / "desktop-tauri" / "dist" / "assets").glob("index-*.js"))
        if dist_js and exe_src.is_file():
            exe_bytes = exe_src.read_bytes()
            if dist_js[-1].name.encode("utf-8") not in exe_bytes:
                raise RuntimeError(
                    f"Refusing to package {exe_src.name}: embedded dist asset '{dist_js[-1].name}' not found. "
                    "Build with `cargo build --release --features custom-protocol` (or `npm run tauri build`)."
                )
        results["desktop"] = install_app(
            exe_src=exe_src,
            icon_src=PROJECT_ROOT / "apps" / "desktop-tauri" / "src-tauri" / "icons" / "icon.ico",
            install_dir=local_app / "CASSANDRA",
            exe_name="CASSANDRA.exe",
            shortcut_name="CASSANDRA",
            description="CASSANDRA — Local-First Personal AI Companion (Gemma 4 E4B Full-VRAM)",
            create_desktop_shortcut=True,
        )

    if target in ("all", "monitor"):
        results["monitor"] = install_app(
            exe_src=PROJECT_ROOT / "apps" / "resource-monitor" / "src-tauri" / "target" / "release" / "cassandra-resource-monitor.exe",
            icon_src=PROJECT_ROOT / "apps" / "resource-monitor" / "src-tauri" / "icons" / "icon.ico",
            install_dir=local_app / "CASSANDRA Resource Monitor",
            exe_name="CASSANDRA Resource Monitor.exe",
            shortcut_name="CASSANDRA Resource Monitor",
            description="CASSANDRA Resource Monitor — Native Windows RAM/VRAM/WDDM Telemetry",
            create_desktop_shortcut=True,
        )

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
