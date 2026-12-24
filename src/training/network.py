"""The neural networks, all starting from ImageNet weights."""

import torch
from torch import nn
from torchvision import models

# Fixed versions, because the default weights of torchvision can change.
NETWORK_WEIGHTS = {
    "resnet18": "IMAGENET1K_V1",
    "mobilenet_v3_small": "IMAGENET1K_V1",
    "efficientnet_b0": "IMAGENET1K_V1",
    "densenet121": "IMAGENET1K_V1",
    "resnet50": "IMAGENET1K_V2",
    "convnext_tiny": "IMAGENET1K_V1",
    "swin_t": "IMAGENET1K_V1",
}


def create_network(name, class_count, pretrained=True):
    """Return the network with a new last layer for our classes."""
    network = models.get_model(name, weights=NETWORK_WEIGHTS[name] if pretrained else None)
    layer_name, layer = [item for item in network.named_modules() if isinstance(item[1], nn.Linear)][-1]
    network.set_submodule(layer_name, nn.Linear(layer.in_features, class_count))
    return network


@torch.no_grad()
def predict(network, batches, device):
    """Return the outputs and the true classes of all images, in their original order."""
    network.eval()
    results = [(network(images.to(device)).float().cpu(), classes) for images, classes in batches]
    outputs, classes = zip(*results)
    return torch.cat(outputs), torch.cat(classes)
