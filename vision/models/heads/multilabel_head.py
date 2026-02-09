"""
Multilabel classification head for disease detection.

Maps backbone features to per-disease probabilities, supporting
simultaneous detection of multiple plant diseases.
"""

import logging
import torch
import torch.nn as nn
from vision.config import HeadConfig

logger = logging.getLogger(__name__)


class MultiLabelHead(nn.Module):
    """
    Multilabel classification head.
    
    Projects backbone features to disease probabilities for each class.
    Supports detection of multiple diseases simultaneously (not mutually exclusive).
    """
    
    def __init__(
        self,
        in_features: int,
        num_classes: int,
        config: HeadConfig | None = None
    ):
        """
        Initialize multilabel head.
        
        Args:
            in_features: Feature dimension from backbone
            num_classes: Number of disease classes
            config: HeadConfig with architecture parameters
        """
        super().__init__()
        
        if in_features < 1 or num_classes < 1:
            raise ValueError(
                f"in_features={in_features}, num_classes={num_classes} "
                f"must be positive"
            )
        
        self.in_features = in_features
        self.num_classes = num_classes
        self.config = config or HeadConfig()
        
        # Build MLP head with optional batch norm
        layers = []
        
        # Hidden layer
        layers.append(nn.Linear(in_features, self.config.hidden_dim))
        if self.config.use_batch_norm:
            layers.append(nn.BatchNorm1d(self.config.hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Dropout(p=self.config.dropout_rate))
        
        # Output layer (logits for multilabel)
        layers.append(nn.Linear(self.config.hidden_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
        
        self._initialize_weights()
        
        logger.debug(
            f"Initialized MultiLabelHead: {in_features} -> "
            f"{self.config.hidden_dim} -> {num_classes}"
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Classify features to disease logits.
        
        Args:
            x: Feature tensor [batch_size, in_features]
        
        Returns:
            logits: [batch_size, num_classes] disease logits
        """
        if x.dim() != 2:
            raise ValueError(f"Expected 2D input, got {x.dim()}D")
        
        if x.shape[1] != self.in_features:
            raise ValueError(
                f"Expected feature dimension {self.in_features}, "
                f"got {x.shape[1]}"
            )
        
        logits = self.classifier(x)
        return logits
    
    def _initialize_weights(self):
        """Initialize weights using uniform distribution."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
