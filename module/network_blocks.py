"""
Network building blocks for QADM-Net
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

class DynamicBlock(nn.Module):
    """
    Dynamic network block that applies sample-specific parameters
    """
    
    def __init__(self, feature_dim: int):
        """
        Initialize dynamic block
        
        Args:
            feature_dim: Dimension of input features
        """
        super(DynamicBlock, self).__init__()
        self.feature_dim = feature_dim
        
        # Default parameters (used when no dynamic parameters provided)
        self.default_weight = nn.Parameter(torch.eye(feature_dim) * 0.1)
        self.default_bias = nn.Parameter(torch.zeros(feature_dim))
    
    def forward(self, x: torch.Tensor, params: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """
        Forward pass with dynamic or default parameters
        
        Args:
            x: Input features [batch_size, feature_dim]
            params: Optional dynamic parameters dict with 'weight' and 'bias'
            
        Returns:
            Enhanced features [batch_size, feature_dim]
        """
        if params is not None and 'weight' in params and 'bias' in params:
            weight = params['weight']
            bias = params['bias']
            
            # Handle batch-specific parameters
            if weight.dim() == 3:  # [batch_size, feature_dim, feature_dim]
                batch_size = x.size(0)
                output = []
                for i in range(batch_size):
                    # Apply sample-specific transformation
                    transformed = torch.matmul(x[i:i+1], weight[i].t()) + bias[i]
                    output.append(transformed)
                output = torch.cat(output, dim=0)
            else:  # Shared parameters
                output = torch.matmul(x, weight.t()) + bias
        else:
            # Use default parameters
            output = torch.matmul(x, self.default_weight.t()) + self.default_bias
        
        # Apply sigmoid for informative features
        informative = torch.sigmoid(output)
        
        # Feature enhancement through element-wise multiplication
        enhanced = x * informative
        
        return enhanced


class ModalityEncoder(nn.Module):
    """
    Encoder for processing individual modality inputs
    """
    
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1):
        """
        Initialize modality encoder
        
        Args:
            input_dim: Input dimension
            output_dim: Output feature dimension
            dropout: Dropout rate
        """
        super(ModalityEncoder, self).__init__()
        
        hidden_dim = (input_dim + output_dim) // 2
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode modality input
        
        Args:
            x: Input tensor [batch_size, input_dim]
            
        Returns:
            Encoded features [batch_size, output_dim]
        """
        return self.encoder(x)


class MultiModalFusion(nn.Module):
    """
    Fusion module for combining features from multiple modalities
    """
    
    def __init__(self, feature_dims: list, output_dim: int, fusion_type: str = 'concat'):
        """
        Initialize fusion module
        
        Args:
            feature_dims: List of feature dimensions for each modality
            output_dim: Output dimension after fusion
            fusion_type: Type of fusion ('concat', 'attention', 'gated')
        """
        super(MultiModalFusion, self).__init__()
        
        self.feature_dims = feature_dims
        self.output_dim = output_dim
        self.fusion_type = fusion_type
        self.num_modalities = len(feature_dims)
        
        if fusion_type == 'concat':
            self.fusion = nn.Linear(sum(feature_dims), output_dim)
        
        elif fusion_type == 'attention':
            # Attention-based fusion
            self.attention_weights = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(dim, dim // 2),
                    nn.ReLU(),
                    nn.Linear(dim // 2, 1),
                    nn.Softmax(dim=0)
                ) for dim in feature_dims
            ])
            self.fusion = nn.Linear(sum(feature_dims), output_dim)
        
        elif fusion_type == 'gated':
            # Gated fusion
            self.gates = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(dim, dim),
                    nn.Sigmoid()
                ) for dim in feature_dims
            ])
            self.fusion = nn.Linear(sum(feature_dims), output_dim)
        
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")
    
    def forward(self, features: list) -> torch.Tensor:
        """
        Fuse multi-modal features
        
        Args:
            features: List of feature tensors for each modality
            
        Returns:
            Fused features [batch_size, output_dim]
        """
        if self.fusion_type == 'concat':
            # Simple concatenation
            fused = torch.cat(features, dim=1)
            output = self.fusion(fused)
        
        elif self.fusion_type == 'attention':
            # Compute attention weights for each modality
            attention_scores = []
            for i, feat in enumerate(features):
                score = self.attention_weights[i](feat)
                attention_scores.append(score)
            
            # Normalize attention scores
            attention_scores = torch.cat(attention_scores, dim=1)
            attention_scores = F.softmax(attention_scores, dim=1)
            
            # Apply attention weights
            weighted_features = []
            for i, feat in enumerate(features):
                weighted = feat * attention_scores[:, i:i+1]
                weighted_features.append(weighted)
            
            # Concatenate and fuse
            fused = torch.cat(weighted_features, dim=1)
            output = self.fusion(fused)
        
        elif self.fusion_type == 'gated':
            # Apply gates to each modality
            gated_features = []
            for i, feat in enumerate(features):
                gate = self.gates[i](feat)
                gated = feat * gate
                gated_features.append(gated)
            
            # Concatenate and fuse
            fused = torch.cat(gated_features, dim=1)
            output = self.fusion(fused)
        
        return output


class Classifier(nn.Module):
    """
    Final classifier head
    """
    
    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.2):
        """
        Initialize classifier
        
        Args:
            input_dim: Input feature dimension
            num_classes: Number of classes
            dropout: Dropout rate
        """
        super(Classifier, self).__init__()
        
        hidden_dim = input_dim // 2
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Classify input features
        
        Args:
            x: Input features [batch_size, input_dim]
            
        Returns:
            Class logits [batch_size, num_classes]
        """
        return self.classifier(x)
