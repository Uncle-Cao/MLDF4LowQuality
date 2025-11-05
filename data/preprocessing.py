"""
Data preprocessing utilities
"""
import torch
import numpy as np
from typing import List, Union, Tuple

def add_noise(data: Union[torch.Tensor, np.ndarray], 
              noise_type: str = 'gaussian', 
              noise_level: float = 0.1) -> Union[torch.Tensor, np.ndarray]:
    """
    Add noise to data
    
    Args:
        data: Input data tensor or array
        noise_type: Type of noise ('gaussian', 'uniform', 'dropout', 'salt_pepper')
        noise_level: Noise intensity (0 to 1)
        
    Returns:
        Noisy data
    """
    is_tensor = isinstance(data, torch.Tensor)
    
    if is_tensor:
        device = data.device
        data_np = data.cpu().numpy()
    else:
        data_np = data.copy()
    
    if noise_type == 'gaussian':
        # Add Gaussian noise
        noise = np.random.randn(*data_np.shape) * noise_level
        noisy = data_np + noise
    
    elif noise_type == 'uniform':
        # Add uniform noise
        noise = (np.random.rand(*data_np.shape) - 0.5) * 2 * noise_level
        noisy = data_np + noise
    
    elif noise_type == 'dropout':
        # Random dropout
        mask = np.random.rand(*data_np.shape) > noise_level
        noisy = data_np * mask
    
    elif noise_type == 'salt_pepper':
        # Salt and pepper noise
        noisy = data_np.copy()
        num_corrupt = int(noise_level * data_np.size)
        
        # Salt noise (high values)
        salt_indices = np.random.choice(
            data_np.size, num_corrupt // 2, replace=False
        )
        salt_indices = np.unravel_index(salt_indices, data_np.shape)
        noisy[salt_indices] = data_np.max() if data_np.size > 0 else 1.0
        
        # Pepper noise (low values)
        pepper_indices = np.random.choice(
            data_np.size, num_corrupt // 2, replace=False
        )
        pepper_indices = np.unravel_index(pepper_indices, data_np.shape)
        noisy[pepper_indices] = data_np.min() if data_np.size > 0 else 0.0
    
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")
    
    if is_tensor:
        noisy = torch.from_numpy(noisy.astype(np.float32)).to(device)
    
    return noisy


def normalize_features(features: List[Union[torch.Tensor, np.ndarray]], 
                      method: str = 'standard') -> List[Union[torch.Tensor, np.ndarray]]:
    """
    Normalize features for each modality
    
    Args:
        features: List of feature tensors/arrays for each modality
        method: Normalization method ('standard', 'minmax', 'l2')
        
    Returns:
        List of normalized features
    """
    normalized = []
    
    for feat in features:
        is_tensor = isinstance(feat, torch.Tensor)
        
        if is_tensor:
            device = feat.device
            feat_np = feat.cpu().numpy()
        else:
            feat_np = feat.copy()
        
        if method == 'standard':
            # Z-score normalization
            mean = feat_np.mean(axis=0, keepdims=True)
            std = feat_np.std(axis=0, keepdims=True) + 1e-8
            norm_feat = (feat_np - mean) / std
        
        elif method == 'minmax':
            # Min-max normalization
            min_val = feat_np.min(axis=0, keepdims=True)
            max_val = feat_np.max(axis=0, keepdims=True)
            range_val = max_val - min_val + 1e-8
            norm_feat = (feat_np - min_val) / range_val
        
        elif method == 'l2':
            # L2 normalization
            l2_norm = np.linalg.norm(feat_np, axis=1, keepdims=True) + 1e-8
            norm_feat = feat_np / l2_norm
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        if is_tensor:
            norm_feat = torch.from_numpy(norm_feat.astype(np.float32)).to(device)
        
        normalized.append(norm_feat)
    
    return normalized


def augment_data(features: List[torch.Tensor], 
                 augmentation_prob: float = 0.5) -> List[torch.Tensor]:
    """
    Apply data augmentation to features
    
    Args:
        features: List of feature tensors for each modality
        augmentation_prob: Probability of applying augmentation
        
    Returns:
        List of augmented features
    """
    augmented = []
    
    for feat in features:
        if np.random.rand() < augmentation_prob:
            # Random augmentation selection
            aug_type = np.random.choice(['scale', 'shift', 'rotate', 'mixup'])
            
            if aug_type == 'scale':
                # Random scaling
                scale = 0.8 + np.random.rand() * 0.4  # 0.8 to 1.2
                aug_feat = feat * scale
            
            elif aug_type == 'shift':
                # Random shift
                shift = (np.random.rand() - 0.5) * 0.2
                aug_feat = feat + shift
            
            elif aug_type == 'rotate':
                # Random rotation (for suitable dimensions)
                if feat.dim() == 2 and feat.size(1) >= 4:
                    # Simple rotation in feature space
                    angle = np.random.rand() * 2 * np.pi
                    cos_a = np.cos(angle)
                    sin_a = np.sin(angle)
                    # Apply rotation to first two dimensions
                    rotated = feat.clone()
                    rotated[:, 0] = cos_a * feat[:, 0] - sin_a * feat[:, 1]
                    rotated[:, 1] = sin_a * feat[:, 0] + cos_a * feat[:, 1]
                    aug_feat = rotated
                else:
                    aug_feat = feat
            
            elif aug_type == 'mixup':
                # Mixup with random sample from batch
                batch_size = feat.size(0)
                if batch_size > 1:
                    idx = torch.randperm(batch_size)
                    lam = np.random.beta(0.2, 0.2)
                    aug_feat = lam * feat + (1 - lam) * feat[idx]
                else:
                    aug_feat = feat
            
            else:
                aug_feat = feat
        else:
            aug_feat = feat
        
        augmented.append(aug_feat)
    
    return augmented


def create_modality_masks(batch_size: int, num_modalities: int, 
                         missing_prob: float = 0.2) -> torch.Tensor:
    """
    Create masks for simulating missing modalities
    
    Args:
        batch_size: Batch size
        num_modalities: Number of modalities
        missing_prob: Probability of missing modality
        
    Returns:
        Binary mask tensor [batch_size, num_modalities]
    """
    # Generate random mask
    mask = torch.rand(batch_size, num_modalities) > missing_prob
    
    # Ensure at least one modality is present
    for i in range(batch_size):
        if mask[i].sum() == 0:
            # Randomly select one modality to keep
            keep_idx = np.random.randint(0, num_modalities)
            mask[i, keep_idx] = 1
    
    return mask.float()


def impute_missing_modalities(features: List[torch.Tensor], 
                             mask: torch.Tensor,
                             method: str = 'zero') -> List[torch.Tensor]:
    """
    Impute missing modalities
    
    Args:
        features: List of feature tensors for each modality
        mask: Binary mask indicating available modalities [batch_size, num_modalities]
        method: Imputation method ('zero', 'mean', 'nearest')
        
    Returns:
        List of imputed features
    """
    imputed = []
    batch_size = features[0].size(0)
    
    for m, feat in enumerate(features):
        modality_mask = mask[:, m].unsqueeze(1)  # [batch_size, 1]
        
        if method == 'zero':
            # Zero imputation
            imputed_feat = feat * modality_mask
        
        elif method == 'mean':
            # Mean imputation
            available_mask = modality_mask.squeeze(1) > 0
            if available_mask.sum() > 0:
                mean_feat = feat[available_mask].mean(dim=0, keepdim=True)
                imputed_feat = torch.where(
                    modality_mask > 0,
                    feat,
                    mean_feat.expand_as(feat)
                )
            else:
                imputed_feat = feat
        
        elif method == 'nearest':
            # Nearest neighbor imputation
            imputed_feat = feat.clone()
            missing_mask = modality_mask.squeeze(1) == 0
            
            if missing_mask.sum() > 0 and (~missing_mask).sum() > 0:
                # Find nearest available sample for each missing sample
                available_feat = feat[~missing_mask]
                
                for idx in missing_mask.nonzero().squeeze(1):
                    # Compute distances to available samples
                    distances = torch.cdist(
                        feat[idx:idx+1], available_feat, p=2
                    )
                    nearest_idx = distances.argmin(dim=1)
                    imputed_feat[idx] = available_feat[nearest_idx]
        
        else:
            raise ValueError(f"Unknown imputation method: {method}")
        
        imputed.append(imputed_feat)
    
    return imputed
