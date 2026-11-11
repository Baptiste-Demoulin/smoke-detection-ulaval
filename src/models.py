"""Définition des modèles. Tous sortent UN logit (fumée / pas de fumée) -> BCEWithLogitsLoss."""
import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    """Baseline : 4 blocs Conv-BN-ReLU-MaxPool puis pooling global et couche linéaire."""

    def __init__(self, widths=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        for c_out in widths:
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, 1))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def build_model(name, pretrained=True):
    """name : simple_cnn | mobilenet_v3 | resnet50 | efficientnet_b0 | efficientnet_b3"""
    if name == "simple_cnn":
        return SimpleCNN()
    if name == "mobilenet_v3":
        m = models.mobilenet_v3_large(weights="IMAGENET1K_V2" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    elif name == "resnet50":
        m = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name in ("efficientnet_b0", "efficientnet_b3"):
        fn = models.efficientnet_b0 if name.endswith("b0") else models.efficientnet_b3
        m = fn(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    else:
        raise ValueError(f"modèle inconnu : {name}")
    return m


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def get_head(model):
    """Dernière couche (nouvelle, entraînée from scratch) : le reste est le « backbone »."""
    if isinstance(model, SimpleCNN):
        return model.head[-1]
    if hasattr(model, "fc"):          # ResNet
        return model.fc
    return model.classifier[-1]       # MobileNetV3, EfficientNet


def split_params(model):
    """(paramètres du backbone, paramètres de la tête)."""
    head_ids = {id(p) for p in get_head(model).parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    head = [p for p in model.parameters() if id(p) in head_ids]
    return backbone, head
