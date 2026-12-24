"""Background module: put a plain grey or a random photo behind the transparent car image."""

from pathlib import Path

from PIL import Image, ImageOps

GREY = (128, 128, 128)


def list_photos(backgrounds_dir, part):
    """Return the background photos of one part (train, val or test)."""
    photos = sorted(Path(backgrounds_dir, part).glob("*.jpg"))
    if not photos:
        raise FileNotFoundError(f"No photos in {backgrounds_dir}/{part}. Run make_backgrounds.py first.")
    return photos


def add_grey(image):
    background = Image.new("RGBA", image.size, GREY)
    return Image.alpha_composite(background, image).convert("RGB")


def add_photo(image, photos, rng):
    """Put a random photo behind the car; only the photo may be mirrored, never the car."""
    with Image.open(rng.choice(photos)) as photo:
        background = photo.convert("RGBA").resize(image.size, Image.BILINEAR)
    if rng.random() < 0.5:
        background = ImageOps.mirror(background)
    return Image.alpha_composite(background, image).convert("RGB")
