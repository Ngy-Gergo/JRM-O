"""Turn a rendered image into the image that a network sees."""

from PIL import Image

from src.generation.sampling import image_rng
from src.training.background import add_grey, add_photo
from src.training.crop import crop_square
from src.training.degradation import degrade
from src.training.occlusion import cover_part, cut_box, move_box, repeat_edge


def load_image(dataset_dir, row, load_modules, photos, seed, epoch=None):
    """Load, crop and change one image of a set.

    The background belongs to the image and never changes. Occlusion and degradation are new in
    every epoch, and are left out if there is no epoch (validation and test).
    """
    def module_rng(module):
        return image_rng(seed, row["model_name"], row["image_index"], module)

    occluded = epoch is not None and "occlusion" in load_modules
    degraded = epoch is not None and "degradation" in load_modules
    box = [float(row[f"box_{side}"]) for side in ("left", "top", "right", "bottom")]

    if occluded:
        occlusion_rng = module_rng(f"occlusion/{epoch}")
        box, edge = cut_box(move_box(box, occlusion_rng), occlusion_rng)

    with Image.open(dataset_dir / row["relative_path"]) as rendered:
        image = crop_square(rendered, box)

    if "background" in load_modules:
        image = add_photo(image, photos, module_rng("background"))
    else:
        image = add_grey(image)

    if occluded:
        image = cover_part(repeat_edge(image, box, edge), occlusion_rng)
    if degraded:
        image = degrade(image, module_rng(f"degradation/{epoch}"))
    return image
