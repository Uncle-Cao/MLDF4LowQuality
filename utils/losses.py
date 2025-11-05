"""
Loss functions for QADM-Net
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

class QADMLoss(nn.Module):
    """
    Joint loss function for QADM-Net combining:
    - Task loss (classification)
    - Sparsity loss
    - Quality gain loss
    """
    
    def __init__(self, task_weight: float = 1.0, 
                 sparsity_weight: float = 0.01,
                 quality_weight: float = 0.1):
        """
        Initialize QADM loss
        
        Args:
            task_weight: Weight for classification loss
            sparsity_weight: Weight for sparsity loss
            quality_weight: Weight for quality gain loss
        """
        super(QADMLoss, self).__init__()
        
        self.task_weight = task_weight
        self.sparsity_weight = sparsity_weight
        self.quality_weight = quality_weight
        
        # Classification loss
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, model_outputs: Dict, labels: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Compute total loss
        
        Args:
            model_outputs: Dictionary containing model outputs
            labels: True class labels
            
        Returns:
            Tuple of (total loss, loss components dictionary)
        """
        # Task loss (classification)
        logits = model_outputs['logits']
        task_loss = self.ce_loss(logits, labels)
        
        # Sparsity loss
        sparsity_loss = model_outputs.get('sparsity_loss', torch.tensor(0.0).to(logits.device))
        
        # Quality gain loss (negative because we want to maximize gain)
        quality_loss = self._compute_quality_loss(model_outputs)
        
        # Total loss
        total_loss = (
            self.task_weight * task_loss +
            self.sparsity_weight * sparsity_loss +
            self.quality_weight * quality_loss
        )
        
        # Loss components for logging
        loss_dict = {
            'total': total_loss,
            'task': task_loss,
            'sparsity': sparsity_loss,
            'quality': quality_loss
        }
        
        return total_loss, loss_dict
    
    def _compute_quality_loss(self, model_outputs: Dict) -> torch.Tensor:
        """
        Compute quality-based loss
        
        Args:
            model_outputs: Model output dictionary
            
        Returns:
            Quality loss value
        """
        device = model_outputs['logits'].device
        quality_loss = torch.tensor(0.0).to(device)
        
        if 'feature_qualities' in model_outputs and 'processed_features' in model_outputs:
            initial_qualities = model_outputs['feature_qualities']
            processed_features = model_outputs['processed_features']
            
            num_modalities = len(initial_qualities)
            
            for m in range(num_modalities):
                # Initial average quality
                init_quality = initial_qualities[m].mean()
                
                # Estimate final quality (simplified)
                # In practice, you might want to re-evaluate with NFCE
                final_features = processed_features[m]
                final_quality_estimate = torch.sigmoid(final_features.mean())
                
                # Quality gain (negative for maximization)
                gain = final_quality_estimate - init_quality
                quality_loss -= gain  # Negative because we maximize
        
        return quality_loss


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for prototype learning in NFCE
    """
    
    def __init__(self, temperature: float = 0.1, margin: float = 1.0):
        """
        Initialize contrastive loss
        
        Args:
            temperature: Temperature for scaling
            margin: Margin for contrastive loss
        """
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.margin = margin
    
    def forward(self, features: torch.Tensor, prototypes: torch.Tensor, 
                labels: torch.Tensor) -> torch.Tensor:
        """
        Compute contrastive loss
        
        Args:
            features: Feature vectors [batch_size, feature_dim]
            prototypes: Class prototypes [num_classes, feature_dim]
            labels: Class labels [batch_size]
            
        Returns:
            Contrastive loss value
        """
        batch_size = features.size(0)
        num_classes = prototypes.size(0)
        
        # Normalize features and prototypes
        features_norm = F.normalize(features, p=2, dim=1)
        prototypes_norm = F.normalize(prototypes, p=2, dim=1)
        
        # Compute similarities
        similarities = torch.matmul(features_norm, prototypes_norm.t()) / self.temperature
        
        # Create label mask
        label_mask = torch.zeros(batch_size, num_classes).to(features.device)
        label_mask.scatter_(1, labels.unsqueeze(1), 1)
        
        # Positive pairs (same class)
        pos_sim = (similarities * label_mask).sum(dim=1)
        
        # Negative pairs (different classes)
        neg_sim = similarities * (1 - label_mask)
        neg_sim = torch.logsumexp(neg_sim, dim=1)
        
        # Contrastive loss
        loss = -pos_sim + neg_sim
        
        return loss.mean()


class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance
    """
    
    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0):
        """
        Initialize focal loss
        
        Args:
            alpha: Class weights
            gamma: Focusing parameter
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss
        
        Args:
            logits: Class logits [batch_size, num_classes]
            labels: Class labels [batch_size]
            
        Returns:
            Focal loss value
        """
        ce_loss = F.cross_entropy(logits, labels, reduction='none')
        p = torch.exp(-ce_loss)
        focal_loss = (1 - p) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[labels]
            focal_loss = alpha_t * focal_loss
        
        return focal_loss.mean()


class DynamicWeightedLoss(nn.Module):
    """
    Dynamically weighted loss based on modality quality
    """
    
    def __init__(self, base_loss: nn.Module = None):
        """
        Initialize dynamic weighted loss
        
        Args:
            base_loss: Base loss function to weight
        """
        super(DynamicWeightedLoss, self).__init__()
        self.base_loss = base_loss or nn.CrossEntropyLoss(reduction='none')
    
    def forward(self, model_outputs: Dict, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute dynamically weighted loss
        
        Args:
            model_outputs: Model output dictionary
            labels: True class labels
            
        Returns:
            Weighted loss value
        """
        logits = model_outputs['logits']
        base_losses = self.base_loss(logits, labels)
        
        # Get modality qualities
        if 'modality_qualities' in model_outputs:
            modality_qualities = model_outputs['modality_qualities']
            
            # Compute average quality per sample
            avg_quality = torch.stack(modality_qualities, dim=1).mean(dim=1)
            
            # Weight losses inversely to quality (low quality → high weight)
            weights = 1.0 / (avg_quality + 0.1)
            weights = weights / weights.mean()  # Normalize
            
            # Apply weights
            weighted_losses = base_losses * weights
        else:
            weighted_losses = base_losses
        
        return weighted_losses.mean()
