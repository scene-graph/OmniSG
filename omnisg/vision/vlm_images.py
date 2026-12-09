"""Image fitting for VLM panels: preserve aspect ratio and enlarge tiny crops."""
from PIL import Image


def fit_panel(image, width, height):
    """Fit into a panel, enlarging as well as shrinking without stretching."""
    if width <= 0 or height <= 0:
        raise ValueError("panel dimensions must be positive")
    scale = min(width / image.width, height / image.height)
    return image.resize((max(1, round(image.width * scale)),
                         max(1, round(image.height * scale))),
                        Image.Resampling.LANCZOS)


def enlarge_crop(image, target_long_edge=768):
    """Enlarge small crops; retain existing resolution for larger images."""
    if max(image.size) >= target_long_edge:
        return image.copy()
    return fit_panel(image, target_long_edge, target_long_edge)


def label_font(size):
    """Bold TrueType font for VLM-facing labels (falls back to PIL's scalable default)."""
    from PIL import ImageFont
    for name in ('DejaVuSans-Bold.ttf', '/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)
