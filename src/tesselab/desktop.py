"""
tesselab desktop [--remove]: an entry in the desktop's app menu that starts Tesselab, with its icon.

On Linux (any desktop that follows the freedesktop.org rules: KDE, GNOME, ...) this writes
~/.local/share/applications/tesselab.desktop and the icon into ~/.local/share/icons/hicolor/. The entry starts the
`tesselab` program of the environment this command runs in (pipx, uv tool, a venv, conda), so it is right however
Tesselab was installed; run it again after moving that environment. Windows and macOS are not done yet.

No Qt here: the command runs without a display.
"""
import os
import sys
from pathlib import Path

ICON = Path(__file__).with_name("icon.svg")
APP_ID = "tesselab"  # the entry's file name; the window says the same (app.setDesktopFileName), so that the
                     # desktop matches the running window to the entry (its icon in the task bar on Wayland)


def data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")


def entry_path() -> Path:
    return data_home() / "applications" / f"{APP_ID}.desktop"


def icon_path() -> Path:
    return data_home() / "icons" / "hicolor" / "scalable" / "apps" / f"{APP_ID}.svg"


def command() -> list:
    """How to start the window from this environment: its `tesselab` script, else its Python with -m tesselab (run
    from a source tree without installing). Absolute paths: an app menu does not know the shell's PATH."""
    script = Path(sys.executable).parent / ("tesselab.exe" if os.name == "nt" else "tesselab")
    return [str(script)] if script.exists() else [sys.executable, "-m", "tesselab"]


def quote(arg: str) -> str:
    """An argument of the Exec line, quoted where the desktop entry rules ask for it. Inside quotes ", `, $ and \\
    are escaped; then every backslash is doubled once more, because the whole value is a string with escapes."""
    if arg and not any(c in arg for c in ' \t\n"\'\\><~|&;$*?#()`='):
        return arg
    inner = "".join("\\" + c if c in '"`$\\' else c for c in arg)
    return ('"' + inner + '"').replace("\\", "\\\\")


def entry_text(cmd: list) -> str:
    return "\n".join([
        "[Desktop Entry]",
        "Type=Application",
        "Name=Tesselab",
        "GenericName=Data analysis",
        "Comment=Analyses of scientific data as small graphs of nodes",
        f"TryExec={cmd[0]}",  # the entry disappears from the menu when that environment is gone
        "Exec=" + " ".join(quote(a) for a in cmd) + " %f",  # %f: a folder or file dropped on the entry opens
        f"Icon={APP_ID}",
        "Terminal=false",
        "Categories=Science;DataVisualization;",
        "Keywords=data;analysis;plot;spectra;",
        f"StartupWMClass={APP_ID}",
        "",
    ])


def install() -> list:
    """Writes the entry and the icon; returns the paths written."""
    entry, icon = entry_path(), icon_path()
    icon.parent.mkdir(parents=True, exist_ok=True)
    icon.write_bytes(ICON.read_bytes())
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(entry_text(command()), encoding="utf-8")
    return [entry, icon]


def remove() -> list:
    """Removes the entry and the icon; returns the paths removed."""
    removed = []
    for path in (entry_path(), icon_path()):
        if path.exists():
            path.unlink()
            removed.append(path)
    return removed


def main(args) -> int:
    if not sys.platform.startswith("linux"):
        print("tesselab desktop: only Linux so far. Start Tesselab with the command tesselab.", file=sys.stderr)
        return 1
    if args.remove:
        removed = remove()
        print("Removed " + ", ".join(map(str, removed)) if removed else "Nothing to remove.")
        return 0
    entry, icon = install()
    print(f"Wrote {entry}\n  and {icon}\nTesselab is in the app menu now. It starts: {' '.join(command())}")
    return 0
