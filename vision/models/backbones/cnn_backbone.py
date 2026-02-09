"""
CNN backbone for plant disease detection.

Simple yet effective feature extraction architecture with batch normalization
and dropout for improved generalization.
"""

import logging
import torch
import torch.nn as nn
from vision.config import BackboneConfig

logger = logging.getLogger(__name__)


class CNNBackbone(nn.Module):
    """
    Convolutional Neural Network backbone for feature extraction.
    
    Progressively extracts features from 3-channel RGB images through
    multiple convolutional blocks with pooling and normalization.
    """
    
    def __init__(self, config: BackboneConfig | None = None):
        """
        Initialize CNN backbone.
        
        Args:
            config: BackboneConfig with architecture parameters
        """
        super().__init__()
        
        self.config = config or BackboneConfig()
        self.output_dim = self.config.final_channels
        
        # Build feature extraction blocks
        self.features = nn.Sequential(
            # Block 1: 3 -> 32 channels
            nn.Conv2d(3, self.config.initial_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(self.config.initial_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=self.config.dropout_rate),
            
            # Block 2: 32 -> 64 channels
            nn.Conv2d(
                self.config.initial_channels,
                self.config.mid_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(self.config.mid_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=self.config.dropout_rate),
            
            # Block 3: 64 -> 128 channels
            nn.Conv2d(
                self.config.mid_channels,
                self.config.final_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(self.config.final_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self._initialize_weights()
        
        logger.debug(
            f"Initialized CNNBackbone with output dimension {self.output_dim}"
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input image.
        
        Args:
            x: Input tensor [batch_size, 3, height, width]
        
        Returns:
            features: [batch_size, final_channels] extracted features
        """
        if x.dim() != 4:
            raise ValueError(f"Expected 4D input, got {x.dim()}D")
        
        x = self.features(x)
        # Flatten: [B, C, 1, 1] -> [B, C]
        x = x.view(x.size(0), -1)
        
        return x
    
    def _initialize_weights(self):
        """Initialize weights using Kaiming initialization for ReLU networks."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
