"""
Global Confidence Normalized Depth (GCND) Module
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import numpy as np

class GCNDModule(nn.Module):
    """
    Global Confidence Normalized Depth Module
    
    Maps modality-level quality scores to dynamic network depths using
    global cross-modal normalization strategy.
    """
    
    def __init__(self, num_modalities: int, max_depth: int):
        """
        Initialize GCND module
        
        Args:
            num_modalities: Number of modalities
            max_depth: Maximum network depth K
        """
        super(GCNDModule, self).__init__()
        
        self.num_modalities = num_modalities
        self.max_depth = max_depth
        
        # Learnable parameters for depth mapping
        self.depth_scale = nn.Parameter(torch.ones(1))
        self.depth_bias = nn.Parameter(torch.zeros(1))
        
        # Global statistics for normalization (updated during training)
        self.register_buffer('global_mean', torch.zeros(1))
        self.register_buffer('global_std', torch.ones(1))
        self.register_buffer('num_samples', torch.zeros(1))
    
    def update_global_stats(self, modality_qualities: List[torch.Tensor]):
        """
        Update global statistics for normalization
        
        Args:
            modality_qualities: List of quality scores for each modality
        """
        # Concatenate all qualities
        all_qualities = torch.cat(modality_qualities, dim=0)
        
        # Update running statistics
        batch_mean = all_qualities.mean()
        batch_std = all_qualities.std() + 1e-6
        
        # Exponential moving average
        momentum = 0.1
        self.global_mean = (1 - momentum) * self.global_mean + momentum * batch_mean
        self.global_std = (1 - momentum) * self.global_std + momentum * batch_std
        self.num_samples += len(all_qualities)
    
    def quality_to_depth_demand(self, modality_qualities: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Convert quality scores to depth demands
        
        Args:
            modality_qualities: List of quality scores [batch_size] for each modality
            
        Returns:
            List of depth demands [batch_size] for each modality
        """
        depth_demands = []
        
        for quality in modality_qualities:
            # Convert quality (high is good) to depth demand (high needs deep network)
            # Quality in [0, 1], depth demand in [0, 1]
            depth_demand = 1.0 - quality
            depth_demands.append(depth_demand)
        
        return depth_demands
    
    def global_normalization(self, depth_demands: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Apply global normalization to depth demands
        
        Args:
            depth_demands: List of depth demands for each modality
            
        Returns:
            List of normalized depth values
        """
        # Stack all depth demands
        all_demands = torch.stack(depth_demands, dim=1)  # [batch_size, num_modalities]
        
        # Apply global normalization
        normalized = (all_demands - self.global_mean) / self.global_std
        
        # Scale and shift with learnable parameters
        normalized = normalized * self.depth_scale + self.depth_bias
        
        # Apply sigmoid to ensure values in [0, 1]
        normalized = torch.sigmoid(normalized)
        
        # Split back into modality list
        normalized_list = [normalized[:, m] for m in range(self.num_modalities)]
        
        return normalized_list
    
    def map_to_discrete_depth(self, normalized_demands: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Map normalized demands to discrete depth values
        
        Args:
            normalized_demands: List of normalized depth demands [batch_size] for each modality
            
        Returns:
            List of discrete depths [batch_size] for each modality
        """
        discrete_depths = []
        
        for demands in normalized_demands:
            # Map [0, 1] to [1, max_depth]
            continuous_depth = demands * (self.max_depth - 1) + 1
            
            # Round to nearest integer
            discrete_depth = torch.round(continuous_depth).long()
            
            # Clamp to valid range
            discrete_depth = torch.clamp(discrete_depth, 1, self.max_depth)
            
            discrete_depths.append(discrete_depth)
        
        return discrete_depths
    
    def forward(self, modality_qualities: List[torch.Tensor], training: bool = True) -> List[torch.Tensor]:
        """
        Forward pass to compute dynamic depths for each modality
        
        Args:
            modality_qualities: List of quality scores [batch_size] for each modality
            training: Whether in training mode (updates global stats)
            
        Returns:
            List of dynamic depths [batch_size] for each modality
        """
        # Update global statistics if training
        if training:
            self.update_global_stats(modality_qualities)
        
        # Convert quality to depth demand
        depth_demands = self.quality_to_depth_demand(modality_qualities)
        
        # Apply global normalization
        normalized_demands = self.global_normalization(depth_demands)
        
        # Map to discrete depths
        discrete_depths = self.map_to_discrete_depth(normalized_demands)
        
        return discrete_depths
    
    def get_depth_distribution(self, depths: List[torch.Tensor]) -> dict:
        """
        Get distribution statistics of assigned depths
        
        Args:
            depths: List of depth tensors for each modality
            
        Returns:
            Dictionary containing depth distribution statistics
        """
        stats = {}
        
        for m, depth in enumerate(depths):
            depth_np = depth.cpu().numpy()
            stats[f'modality_{m}'] = {
                'mean': float(np.mean(depth_np)),
                'std': float(np.std(depth_np)),
                'min': int(np.min(depth_np)),
                'max': int(np.max(depth_np)),
                'histogram': np.histogram(depth_np, bins=self.max_depth, range=(1, self.max_depth+1))[0].tolist()
            }
        
        return stats
