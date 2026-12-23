from functools import cache
from pathlib import Path
from typing import NamedTuple


class CarDetails(NamedTuple):
    car_color: str = ""
    car_model: str = ""
    model_confidence: float | None = None


@cache
def _classifier():
    import torch
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
    from torchvision.transforms import InterpolationMode

    checkpoint = torch.hub.load_state_dict_from_url(
        "https://huggingface.co/rdo1/euro-dashcam-vehicle-classifier-117/resolve/"
        "14f72c36965d891642566debf5a1cda7e6481d5d/model.pt",
        model_dir=Path(__file__).parent / ".vehicle-models",
        file_name="euro-dashcam-3ad97866.pt", check_hash=True, weights_only=True, map_location="cpu",
    )
    labels = checkpoint["classes"]
    model = convnext_tiny(num_classes=len(labels))
    model.load_state_dict(checkpoint["state_dict"])
    transform = ConvNeXt_Tiny_Weights.DEFAULT.transforms(
        resize_size=224, interpolation=InterpolationMode.BICUBIC
    )
    return model.eval(), labels, transform


def _paint_color(crop):
    import cv2
    import numpy as np

    # Sample the body below the windows, away from the road and wheels.
    body = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)[26:47, 12:52]
    bgr = np.median(body, axis=(0, 1), keepdims=True).astype(np.uint8)
    hue, saturation, value = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0, 0]
    if value < 75:
        return "black"
    if saturation < 65:
        return "gray" if value < 140 else "silver" if value < 200 else "white"
    colors = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "red")
    return colors[np.searchsorted([9, 21, 34, 84, 129, 149, 169], hue)]


def identify_car(crop):
    import torch
    from PIL import Image

    height, width = crop.shape[:2]
    if min(height, width) < 56 or width > 2.4 * height:
        return CarDetails()  # Wait for a larger, more complete view.
    model, labels, transform = _classifier()
    image = transform(Image.fromarray(crop[:, :, ::-1]))
    with torch.inference_mode():
        score, index = model(image[None]).softmax(1)[0].max(0)
    return CarDetails(_paint_color(crop), labels[index.item()].replace("|", " "), round(score.item(), 4))
