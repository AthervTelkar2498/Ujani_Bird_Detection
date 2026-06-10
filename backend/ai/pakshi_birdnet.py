"""
PakshiDrishti v2.0 — PakshiBirdNet with ResNet18 Backbone
Dual-head classifier: species + behaviour.
Input: 224×224 RGB crop from YOLO detection.
Transfer learning from ImageNet1K pretrained ResNet18.

Species count is dynamic — set at construction time from dataset.yaml.
"""

import logging
from typing import Any

import numpy as np  # type: ignore
import torch  # type: ignore
import torch.nn as nn  # type: ignore
import torchvision.transforms as T  # type: ignore
from torchvision.models import resnet18, ResNet18_Weights  # type: ignore

from backend.config import BEHAVIOUR_CLASSES

logger = logging.getLogger(__name__)


class PakshiBirdNet(nn.Module):
    """
    Dual-head bird classifier using pretrained ResNet18 backbone.

    Why ResNet18 instead of ResNet50:
      - ResNet18 fits comfortably in RTX 4050 6GB alongside YOLOv8-S
      - Still 11.7M parameters vs our old 423K — 27x more capacity
      - Already trained on ImageNet — knows feathers, shapes, textures
      - Fine-tuning converges in 20-30 epochs instead of 80

    Architecture:
      ResNet18 backbone (pretrained=True, weights=IMAGENET1K_V1)
        → removes original FC layer
        → outputs 512-dim feature vector (Global Avg Pool output)
      Dropout(p=0.4)
      Shared FC: Linear(512 → 256) → ReLU → Dropout(0.3)
      Species Head:   Linear(256 → num_species)   → Softmax
      Behaviour Head: Linear(256 → num_behaviour) → Softmax

    num_species is set dynamically at construction time from dataset.yaml.
    This allows the same architecture to work with 7, 16, 20, or any
    number of species without code changes.
    """

    def __init__(self, num_species: int = 16, num_behaviour: int = 6):
        super().__init__()
        self.num_species = num_species
        self.num_behaviour = num_behaviour

        # Load pretrained ResNet18 — downloads ~45MB once
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

        # Remove the original ResNet classification head (FC layer)
        # Keep everything up to the avgpool layer
        # Output shape after avgpool: [batch, 512, 1, 1]
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])

        # Shared classification head
        self.shared_head = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
        )

        # Dual output heads
        self.species_head = nn.Linear(256, num_species)
        self.behaviour_head = nn.Linear(256, num_behaviour)

        # Initialize only the NEW layers (backbone stays pretrained)
        nn.init.xavier_uniform_(self.shared_head[1].weight)
        nn.init.zeros_(self.shared_head[1].bias)
        nn.init.xavier_uniform_(self.species_head.weight)
        nn.init.zeros_(self.species_head.bias)
        nn.init.xavier_uniform_(self.behaviour_head.weight)
        nn.init.zeros_(self.behaviour_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x shape: [batch, 3, 224, 224]
        features = self.backbone(x)                       # [batch, 512, 1, 1]
        features = features.view(features.size(0), -1)    # [batch, 512]
        shared = self.shared_head(features)                # [batch, 256]
        sp_logits = self.species_head(shared)              # [batch, N_sp]
        bh_logits = self.behaviour_head(shared)            # [batch, 6]
        return sp_logits, bh_logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Transforms (ImageNet normalisation for pretrained ResNet backbone) ──

TRAIN_TRANSFORM = T.Compose([
    T.Resize((256, 256)),
    T.RandomCrop(224),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomVerticalFlip(p=0.2),       # drone top-down images
    T.RandomRotation(degrees=30),       # birds at any angle
    T.ColorJitter(
        brightness=0.4, contrast=0.4,
        saturation=0.3, hue=0.1,
    ),
    T.RandomGrayscale(p=0.05),          # robustness to grey birds
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

VAL_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])
