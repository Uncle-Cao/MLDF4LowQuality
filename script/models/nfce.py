"""
Noise-free Confidence Estimation (NFCE) Module
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional
import numpy as np

class NFCEModule(nn.Module):
    """
    Noise-free Confidence Estimation Module
    
    This module learns noise-free prototypes and provides quality assessment
    at both modality-level and feature-level.
    """
    
    def __init__(self, num_classes: int, num_modalities: int, feature_dims: List[int], 
                 temperature: float = 0.1):
        """
        Initialize NFCE module
        
        Args:
            num_classes: Number of classes
            num_modalities: Number of modalities
            feature_dims: Feature dimensions for each modality
            temperature: Temperature for softmax operations
        """
        super(NFCEModule, self).__init__()
        
        self.num_classes = num_classes
        self.num_modalities = num_modalities
        self.feature_dims = feature_dims
        self.temperature = temperature
        
        # Initialize prototypes for each class and modality
        self.prototypes = nn.ParameterList()
        for m in range(num_modalities):
            modality_prototypes = nn.Parameter(
                torch.randn(num_classes, feature_dims[m]) * 0.01
            )
            self.prototypes.append(modality_prototypes)
        
        # Modality-specific encoders for feature enhancement
        self.encoders = nn.ModuleList()
        for m in range(num_modalities):
            encoder = nn.Sequential(
                nn.Linear(feature_dims[m], feature_dims[m] * 2),
                nn.ReLU(),
                nn.Linear(feature_dims[m] * 2, feature_dims[m]),
                nn.LayerNorm(feature_dims[m])
            )
            self.encoders.append(encoder)
    
    def optimize_prototypes(self, data_loader, num_epochs: int = 50, lr: float = 0.01):
        """
        Pre-optimize prototypes to be noise-free
        
        Args:
            data_loader: DataLoader containing training data
            num_epochs: Number of optimization epochs
            lr: Learning rate for prototype optimization
        """
        optimizer = torch.optim.Adam(self.prototypes, lr=lr)
        
        for epoch in range(num_epochs):
            total_loss = 0.0
            
            for batch in data_loader:
                features, labels = batch  # features is a list of modality features
                
                # Compute initial prototypes as mean of class features
                class_means = self._compute_class_means(features, labels)
                
                # Compute robustness loss
                loss = self._robustness_loss(class_means)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch + 1) % 10 == 0:
                print(f"Prototype optimization epoch {epoch+1}/{num_epochs}, Loss: {total_loss:.4f}")
    
    def _compute_class_means(self, features: List[torch.Tensor], labels: torch.Tensor) -> List[torch.Tensor]:
        """
        Compute mean features for each class and modality
        
        Args:
            features: List of feature tensors for each modality
            labels: Class labels
            
        Returns:
            List of class mean tensors for each modality
        """
        class_means = []
        
        for m in range(self.num_modalities):
            modality_means = torch.zeros_like(self.prototypes[m])
            
            for c in range(self.num_classes):
                class_mask = (labels == c)
                if class_mask.sum() > 0:
                    class_features = features[m][class_mask]
                    enhanced_features = self.encoders[m](class_features)
                    modality_means[c] = enhanced_features.mean(dim=0)
            
            class_means.append(modality_means)
        
        return class_means
    
    def _robustness_loss(self, prototypes: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute robustness loss for prototype optimization
        
        Args:
            prototypes: List of prototype tensors for each modality
            
        Returns:
            Robustness loss value
        """
        loss = 0.0
        
        # Cross-modal mutual information term
        for i in range(self.num_modalities):
            for j in range(i+1, self.num_modalities):
                # Compute mutual information between modalities
                mi = self._mutual_information(prototypes[i], prototypes[j])
                loss -= mi  # Maximize mutual information
        
        # Inter-class orthogonality term
        for m in range(self.num_modalities):
            proto_m = prototypes[m]
            
            # Compute cosine similarity between all class prototypes
            proto_norm = F.normalize(proto_m, p=2, dim=1)
            similarity = torch.matmul(proto_norm, proto_norm.t())
            
            # Encourage orthogonality (minimize similarity for different classes)
            mask = 1 - torch.eye(self.num_classes).to(similarity.device)
            loss += (similarity * mask).abs().mean()
        
        return loss
    
    def _mutual_information(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute mutual information between two sets of features
        
        Args:
            x, y: Feature tensors
            
        Returns:
            Mutual information estimate
        """
        # Simple approximation using correlation
        x_flat = x.view(x.size(0), -1)
        y_flat = y.view(y.size(0), -1)
        
        # Normalize
        x_norm = F.normalize(x_flat, p=2, dim=1)
        y_norm = F.normalize(y_flat, p=2, dim=1)
        
        # Compute correlation
        correlation = torch.abs(torch.matmul(x_norm, y_norm.t())).mean()
        
        return correlation
    
    def estimate_modality_quality(self, features: List[torch.Tensor], labels: torch.Tensor) -> List[torch.Tensor]:
        """
        Estimate modality-level quality for input samples
        
        Args:
            features: List of feature tensors for each modality [batch_size, feature_dim]
            labels: True class labels [batch_size]
            
        Returns:
            List of modality quality scores [batch_size] for each modality
        """
        modality_qualities = []
        
        for m in range(self.num_modalities):
            # Compute cosine similarity with all class prototypes
            features_m = features[m]  # [batch_size, feature_dim]
            prototypes_m = self.prototypes[m]  # [num_classes, feature_dim]
            
            # Normalize features and prototypes
            features_norm = F.normalize(features_m, p=2, dim=1)
            prototypes_norm = F.normalize(prototypes_m, p=2, dim=1)
            
            # Compute similarities [batch_size, num_classes]
            similarities = torch.matmul(features_norm, prototypes_norm.t()) / self.temperature
            
            # Apply softmax to get probability distribution
            probs = F.softmax(similarities, dim=1)  # [batch_size, num_classes]
            
            # Extract true class probability as quality score
            batch_size = features_m.size(0)
            quality = probs[torch.arange(batch_size), labels]  # [batch_size]
            
            modality_qualities.append(quality)
        
        return modality_qualities
    
    def estimate_feature_quality(self, features: List[torch.Tensor], labels: torch.Tensor) -> List[torch.Tensor]:
        """
        Estimate feature-level quality for input samples
        
        Args:
            features: List of feature tensors for each modality [batch_size, feature_dim]
            labels: True class labels [batch_size]
            
        Returns:
            List of feature quality vectors [batch_size, feature_dim] for each modality
        """
        feature_qualities = []
        
        for m in range(self.num_modalities):
            features_m = features[m]  # [batch_size, feature_dim]
            prototypes_m = self.prototypes[m]  # [num_classes, feature_dim]
            batch_size = features_m.size(0)
            feature_dim = features_m.size(1)
            
            # Compute element-wise absolute differences
            # Expand dimensions for broadcasting
            features_expanded = features_m.unsqueeze(1)  # [batch_size, 1, feature_dim]
            prototypes_expanded = prototypes_m.unsqueeze(0)  # [1, num_classes, feature_dim]
            
            # Compute absolute differences [batch_size, num_classes, feature_dim]
            abs_diff = torch.abs(features_expanded - prototypes_expanded)
            
            # Apply softmax over class dimension for each feature
            # Negative because smaller difference means higher quality
            similarities = -abs_diff / self.temperature
            probs = F.softmax(similarities, dim=1)  # [batch_size, num_classes, feature_dim]
            
            # Extract true class probability for each feature dimension
            quality = torch.zeros(batch_size, feature_dim).to(features_m.device)
            for i in range(batch_size):
                quality[i] = probs[i, labels[i], :]  # [feature_dim]
            
            feature_qualities.append(quality)
        
        return feature_qualities
    
    def forward(self, features: List[torch.Tensor], labels: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Forward pass to compute both modality and feature level qualities
        
        Args:
            features: List of feature tensors for each modality
            labels: True class labels
            
        Returns:
            Tuple of (modality_qualities, feature_qualities)
        """
        modality_qualities = self.estimate_modality_quality(features, labels)
        feature_qualities = self.estimate_feature_quality(features, labels)
        
        return modality_qualities, feature_qualities
