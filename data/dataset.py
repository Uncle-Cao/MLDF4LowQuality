"""
Multi-modal dataset implementation
"""
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional
import os
import pickle

class MultiModalDataset(Dataset):
    """
    Multi-modal dataset for QADM-Net
    """
    
    def __init__(self, data_path: str = None, mode: str = 'train', 
                 num_modalities: int = 3, feature_dims: List[int] = None,
                 num_samples: int = 1000, num_classes: int = 10,
                 noise_level: float = 0.0, synthetic: bool = True):
        """
        Initialize dataset
        
        Args:
            data_path: Path to data file (if not synthetic)
            mode: Dataset mode ('train', 'val', 'test')
            num_modalities: Number of modalities
            feature_dims: Feature dimensions for each modality
            num_samples: Number of samples (for synthetic data)
            num_classes: Number of classes
            noise_level: Noise level to add to features
            synthetic: Whether to generate synthetic data
        """
        self.mode = mode
        self.num_modalities = num_modalities
        self.num_classes = num_classes
        self.noise_level = noise_level
        
        if feature_dims is None:
            feature_dims = [128] * num_modalities
        self.feature_dims = feature_dims
        
        if synthetic:
            # Generate synthetic multi-modal data
            self.data, self.labels = self._generate_synthetic_data(
                num_samples, num_modalities, feature_dims, num_classes
            )
        else:
            # Load real data from file
            self.data, self.labels = self._load_data(data_path)
        
        # Add noise if specified
        if noise_level > 0:
            self.data = self._add_noise(self.data, noise_level)
    
    def _generate_synthetic_data(self, num_samples: int, num_modalities: int, 
                                feature_dims: List[int], num_classes: int) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Generate synthetic multi-modal data
        
        Args:
            num_samples: Number of samples to generate
            num_modalities: Number of modalities
            feature_dims: Feature dimensions for each modality
            num_classes: Number of classes
            
        Returns:
            Tuple of (data list, labels array)
        """
        np.random.seed(42)
        
        # Generate class centers for each modality
        class_centers = []
        for m in range(num_modalities):
            centers = np.random.randn(num_classes, feature_dims[m]) * 2
            class_centers.append(centers)
        
        # Generate samples
        data = [[] for _ in range(num_modalities)]
        labels = []
        
        for i in range(num_samples):
            # Random class
            label = np.random.randint(0, num_classes)
            labels.append(label)
            
            # Generate features for each modality
            for m in range(num_modalities):
                # Sample around class center with some variance
                center = class_centers[m][label]
                variance = 0.5 + np.random.rand() * 0.5  # Variable variance
                sample = center + np.random.randn(feature_dims[m]) * variance
                data[m].append(sample)
        
        # Convert to numpy arrays
        for m in range(num_modalities):
            data[m] = np.array(data[m], dtype=np.float32)
        labels = np.array(labels, dtype=np.long)
        
        return data, labels
    
    def _load_data(self, data_path: str) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Load data from file
        
        Args:
            data_path: Path to data file
            
        Returns:
            Tuple of (data list, labels array)
        """
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        with open(data_path, 'rb') as f:
            data_dict = pickle.load(f)
        
        data = data_dict['features']  # List of modality features
        labels = data_dict['labels']
        
        return data, labels
    
    def _add_noise(self, data: List[np.ndarray], noise_level: float) -> List[np.ndarray]:
        """
        Add noise to data
        
        Args:
            data: List of modality data arrays
            noise_level: Noise level (0 to 1)
            
        Returns:
            Noisy data
        """
        noisy_data = []
        
        for m in range(len(data)):
            # Different noise patterns for different modalities
            if m == 0:
                # Gaussian noise
                noise = np.random.randn(*data[m].shape) * noise_level
                noisy = data[m] + noise
            elif m == 1:
                # Random dropout
                mask = np.random.rand(*data[m].shape) > noise_level
                noisy = data[m] * mask
            else:
                # Salt and pepper noise
                noisy = data[m].copy()
                num_corrupt = int(noise_level * data[m].size)
                corrupt_indices = np.random.choice(
                    data[m].size, num_corrupt, replace=False
                )
                corrupt_indices = np.unravel_index(corrupt_indices, data[m].shape)
                noisy[corrupt_indices] = np.random.randn(num_corrupt) * 3
            
            noisy_data.append(noisy.astype(np.float32))
        
        return noisy_data
    
    def __len__(self) -> int:
        """Get dataset length"""
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Get item from dataset
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (modality features list, label)
        """
        # Get features for each modality
        features = []
        for m in range(self.num_modalities):
            feat = torch.from_numpy(self.data[m][idx])
            features.append(feat)
        
        # Get label
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return features, label
    
    def get_subset(self, indices: List[int]) -> 'MultiModalDataset':
        """
        Get subset of dataset
        
        Args:
            indices: Indices to select
            
        Returns:
            New dataset with subset of data
        """
        subset_data = []
        for m in range(self.num_modalities):
            subset_data.append(self.data[m][indices])
        subset_labels = self.labels[indices]
        
        # Create new dataset instance
        subset_dataset = MultiModalDataset(
            mode=self.mode,
            num_modalities=self.num_modalities,
            feature_dims=self.feature_dims,
            num_classes=self.num_classes,
            synthetic=False
        )
        subset_dataset.data = subset_data
        subset_dataset.labels = subset_labels
        
        return subset_dataset


def collate_multimodal(batch: List[Tuple[List[torch.Tensor], torch.Tensor]]) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """
    Custom collate function for multi-modal data
    
    Args:
        batch: List of (features, label) tuples
        
    Returns:
        Tuple of (batched features list, batched labels)
    """
    # Separate features and labels
    features_list = []
    labels_list = []
    
    for features, label in batch:
        features_list.append(features)
        labels_list.append(label)
    
    # Stack features for each modality
    num_modalities = len(features_list[0])
    batched_features = []
    
    for m in range(num_modalities):
        modality_features = [f[m] for f in features_list]
        batched = torch.stack(modality_features, dim=0)
        batched_features.append(batched)
    
    # Stack labels
    batched_labels = torch.stack(labels_list, dim=0)
    
    return batched_features, batched_labels


def create_data_loaders(config, noise_levels: Optional[List[float]] = None) -> Dict:
    """
    Create data loaders for training, validation, and testing
    
    Args:
        config: Configuration object
        noise_levels: Optional list of noise levels for testing
        
    Returns:
        Dictionary of data loaders
    """
    # Create datasets
    train_dataset = MultiModalDataset(
        mode='train',
        num_modalities=config.num_modalities,
        feature_dims=config.feature_dims,
        num_samples=1000,
        num_classes=config.num_classes,
        noise_level=0.0,
        synthetic=True
    )
    
    val_dataset = MultiModalDataset(
        mode='val',
        num_modalities=config.num_modalities,
        feature_dims=config.feature_dims,
        num_samples=200,
        num_classes=config.num_classes,
        noise_level=0.0,
        synthetic=True
    )
    
    # Create test datasets with different noise levels
    test_datasets = {}
    if noise_levels is None:
        noise_levels = [0.0, 0.1, 0.2, 0.3]
    
    for noise_level in noise_levels:
        test_dataset = MultiModalDataset(
            mode='test',
            num_modalities=config.num_modalities,
            feature_dims=config.feature_dims,
            num_samples=300,
            num_classes=config.num_classes,
            noise_level=noise_level,
            synthetic=True
        )
        test_datasets[f'noise_{noise_level}'] = test_dataset
    
    # Create data loaders
    loaders = {
        'train': DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_multimodal,
            num_workers=2
        ),
        'val': DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=collate_multimodal,
            num_workers=2
        )
    }
    
    # Add test loaders
    for key, dataset in test_datasets.items():
        loaders[f'test_{key}'] = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=collate_multimodal,
            num_workers=2
        )
    
    return loaders
