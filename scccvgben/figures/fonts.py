"""Font helpers shared by manuscript figure renderers.

Arial is not a free font, so this repository does not contain it. The figures
use an Arial that is installed on the computer or lies in the folder named by
``SCCCVGBEN_FONT_DIR``. Without one they use Liberation Sans, which has the
same letter widths, and then DejaVu Sans, which comes with Matplotlib.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def font_dir_candidates() -> tuple[Path, ...]:
    """Return the folders that may hold your own Arial files."""
    env = os.environ.get("SCCCVGBEN_FONT_DIR")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env).expanduser())
    root = _repo_root()
    candidates.extend([
        root / "fonts",
        root.parent / "FONTS",
        root.parent / "fonts",
    ])
    seen: set[Path] = set()
    unique: list[Path] = []
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved not in seen:
            unique.append(candidate)
            seen.add(resolved)
    return tuple(unique)


_MIN_VALID_TTF_BYTES = 90_000  # Arial Italic ~62 KB on disk indicates a stub/corrupt file.


def _looks_valid_ttf(path: Path) -> bool:
    try:
        return path.stat().st_size >= _MIN_VALID_TTF_BYTES
    except OSError:
        return False


@lru_cache(maxsize=1)
def arial_font_paths() -> dict[str, Path]:
    """Find Arial regular/bold/italic faces in the configured font folders.

    Files smaller than ``_MIN_VALID_TTF_BYTES`` are skipped: truncated Arial
    files crash matplotlib's PDF font subsetter on embed.
    """
    names = {
        "regular": ("Arial.ttf", "arial.ttf"),
        "bold": ("Arial Bold.ttf", "Arial-Bold.ttf", "arialbd.ttf"),
        "italic": ("Arial Italic.ttf", "Arial-Italic.ttf", "ariali.ttf"),
        "bold_italic": (
            "Arial Bold Italic.ttf",
            "Arial-BoldItalic.ttf",
            "Arial Bold Italic.otf",
            "arialbi.ttf",
        ),
    }
    found: dict[str, Path] = {}
    for directory in font_dir_candidates():
        if not directory.is_dir():
            continue
        for face, candidates in names.items():
            if face in found:
                continue
            for name in candidates:
                path = directory / name
                if path.exists() and _looks_valid_ttf(path):
                    found[face] = path
                    break
    return found


def arial_font_path(*, bold: bool = False, italic: bool = False) -> Path | None:
    """Return a concrete Arial face path for PIL or ``None`` if unavailable."""
    paths = arial_font_paths()
    if bold and italic:
        return paths.get("bold_italic") or paths.get("bold") or paths.get("italic") or paths.get("regular")
    if bold:
        return paths.get("bold") or paths.get("regular")
    if italic:
        return paths.get("italic") or paths.get("regular")
    return paths.get("regular")


def _installed_font(family: str, *, bold: bool, italic: bool) -> Path | None:
    """Return the file of an installed font family, or ``None``."""
    try:
        from matplotlib import font_manager
    except Exception:
        return None
    wanted = font_manager.FontProperties(
        family=family,
        weight="bold" if bold else "normal",
        style="italic" if italic else "normal",
    )
    try:
        return Path(font_manager.findfont(wanted, fallback_to_default=False))
    except ValueError:
        return None


def figure_font_path(*, bold: bool = False, italic: bool = False) -> Path | None:
    """Return the font file for PIL: Arial, else Liberation Sans, else DejaVu Sans."""
    path = arial_font_path(bold=bold, italic=italic)
    for family in ("Arial", "Liberation Sans", "DejaVu Sans"):
        path = path or _installed_font(family, bold=bold, italic=italic)
    return path


def register_arial_with_matplotlib() -> bool:
    """Register local Arial TTFs with Matplotlib and report availability."""
    try:
        from matplotlib import font_manager
    except Exception:
        return False
    registered = False
    for path in arial_font_paths().values():
        try:
            font_manager.fontManager.addfont(str(path))
            registered = True
        except Exception:
            continue
    return registered
