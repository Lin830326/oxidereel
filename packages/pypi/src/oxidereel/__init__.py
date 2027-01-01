"""OxideReel Python wrapper for the pure-Rust + wgpu headless GPU video engine."""

from .cli import VERSION, ensure_binary, frame, render, run

__all__ = ["VERSION", "ensure_binary", "frame", "render", "run"]
__version__ = VERSION
