"""
Plant disease classification model architecture.

Modular design with configurable backbone and classification head.
Supports both multilabel and multiclass disease detection.
"""

import logging
from typing import Dict, Any
import torch
import torch.nn as nn

from vision.config import ModelConfig, BackboneConfig, HeadConfig
from .backbones.cnn_backbone import CNNBackbone
from .heads.multilabel_head import MultiLabelHead

logger = logging.getLogger(__name__)


class PlantDiseaseModel(nn.Module):
    """
    Plant disease classification model.
    
    Combines a CNN backbone with a classification head for multilabel
    disease detection from plant leaf images.
    """
    
    def __init__(
        self,
        num_classes: int,
        backbone_config: BackboneConfig | None = None,
        head_config: HeadConfig | None = None,
    ):
        """
        Initialize model.
        
        Args:
            num_classes: Number of disease classes to detect
            backbone_config: CNN backbone configuration
            head_config: Classification head configuration
        """
        super().__init__()
        
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")
        
        self.num_classes = num_classes
        self.backbone_config = backbone_config or BackboneConfig()
        self.head_config = head_config or HeadConfig()
        
        # Build architecture
        self.backbone = CNNBackbone(config=self.backbone_config)
        self.head = MultiLabelHead(
            in_features=self.backbone_config.final_channels,
            num_classes=num_classes,
            config=self.head_config
        )
        
        logger.info(
            f"Initialized PlantDiseaseModel with {num_classes} classes. "
            f"Backbone: {self.backbone.__class__.__name__}, "
            f"Head: {self.head.__class__.__name__}"
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch_size, 3, height, width]
        
        Returns:
            logits: [batch_size, num_classes] classification logits
        """
        if x.dim() != 4 or x.shape[1] != 3:
            raise ValueError(
                f"Expected input shape [B, 3, H, W], got {x.shape}"
            )
        
        features = self.backbone(x)
        logits = self.head(features)
        
        return logits
    
    def get_config(self) -> Dict[str, Any]:
        """Return model configuration for reproducibility."""
        return {
            "num_classes": self.num_classes,
            "backbone": vars(self.backbone_config),
            "head": vars(self.head_config),
        }
    
    def get_num_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
