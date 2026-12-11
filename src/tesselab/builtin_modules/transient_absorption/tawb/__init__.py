__version__ = "1.5.1"


def environment():
    """Exact software environment, recorded in reports, exports and projects."""
    import platform
    import sys
    env = {"TA Workbench": __version__, "Python": sys.version.split()[0], "platform": platform.platform()}
    from importlib import metadata
    for mod in ("numpy", "scipy", "matplotlib", "PyQt6", "pyqtgraph", "KiMoPack", "lmfit", "pandas"):
        try:
            env[mod] = metadata.version(mod)          # from the installed package, without importing it
        except Exception:  # noqa: BLE001  (e.g. a frozen program without package metadata)
            try:
                env[mod] = getattr(__import__(mod), "__version__", "unknown")
            except Exception:  # noqa: BLE001
                env[mod] = "not installed"
    return env
