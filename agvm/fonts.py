"""One readable font on every platform."""

from PIL import ImageFont


def load_font(size: int = 13):
    """Pillow's bundled scalable font, or its bitmap font on old versions."""
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):       # Pillow < 10.1, or built without FreeType
        return ImageFont.load_default()
