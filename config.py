"""
Configuration file for QADM-Net
"""
import os
import torch

class Config:
    """Configuration class for QADM-Net"""
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Model parameters
    num_modalities = 3  # Number of input modalities
    num_classes = 10  # Number of classification classes
    max_depth = 5  # Maximum network depth K
    feature_dims = [128, 128, 128]  # Feature dimensions for each modality
    hidden_dim = 256  # Hidden dimension for LSTM in LGP
    
    # NFCE module parameters
    prototype_lr = 0.01
    prototype_epochs = 50
    temperature = 0.1  # Temperature for softmax in prototype optimization
    
    # GCND module parameters
    normalize_method = 'global'  # 'global' or 'local'
    depth_distribution = 'uniform'  # 'uniform' or 'adaptive'
    
    # LGP module parameters
    lstm_layers = 2
    lstm_dropout = 0.1
    sparsity_weight = 0.01  # Weight for sparsity loss
    quality_gain_weight = 0.1  # Weight for quality gain in loss
    
    # Training parameters
    batch_size = 32
    learning_rate = 0.001
    weight_decay = 1e-4
    num_epochs = 100
    patience = 10  # Early stopping patience
    
    # Loss weights
    task_loss_weight = 1.0
    sparsity_loss_weight = 0.01
    quality_loss_weight = 0.1
    
    # Data parameters
    train_split = 0.7
    val_split = 0.15
    test_split = 0.15
    noise_levels = [0.0, 0.1, 0.2, 0.3]  # Different noise levels for testing
    
    # Paths
    data_dir = './data/datasets/'
    checkpoint_dir = './experiments/checkpoints/'
    log_dir = './experiments/logs/'
    result_dir = './experiments/results/'
    
    # Create directories if they don't exist
    for dir_path in [data_dir, checkpoint_dir, log_dir, result_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Logging
    log_interval = 10  # Log training status every N batches
    save_interval = 5  # Save checkpoint every N epochs
    
    # Random seed
    seed = 42
    
    @classmethod
    def get_config_dict(cls):
        """Return configuration as dictionary"""
        return {
            key: value for key, value in cls.__dict__.items()
            if not key.startswith('__') and not callable(value)
        }
    
    @classmethod
    def print_config(cls):
        """Print configuration"""
        print("\n" + "="*50)
        print("QADM-Net Configuration")
        print("="*50)
        for key, value in cls.get_config_dict().items():
            print(f"{key:25s}: {value}")
        print("="*50 + "\n")
