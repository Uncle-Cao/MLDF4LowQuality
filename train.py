"""
Training script for QADM-Net
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import argparse
import os
import json
from tqdm import tqdm
from typing import Dict, List
import random

from config import Config
from models import QADMNet
from data import create_data_loaders
from utils import QADMLoss, compute_accuracy, plot_training_history
from utils.metrics import compute_modality_performance

def set_random_seed(seed: int):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def train_epoch(model: nn.Module, data_loader, loss_fn: nn.Module, 
                optimizer: optim.Optimizer, device: torch.device) -> Dict:
    """
    Train model for one epoch
    
    Args:
        model: QADM-Net model
        data_loader: Training data loader
        loss_fn: Loss function
        optimizer: Optimizer
        device: Device to run on
        
    Returns:
        Dictionary of training metrics
    """
    model.train()
    
    total_loss = 0.0
    total_task_loss = 0.0
    total_sparsity_loss = 0.0
    total_quality_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    progress_bar = tqdm(data_loader, desc='Training')
    
    for batch_idx, (features, labels) in enumerate(progress_bar):
        # Move data to device
        features = [f.to(device) for f in features]
        labels = labels.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(features, labels)
        
        # Compute loss
        loss, loss_dict = loss_fn(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Update weights
        optimizer.step()
        
        # Compute accuracy
        predictions = torch.argmax(outputs['logits'], dim=1)
        correct = (predictions == labels).sum().item()
        
        # Update metrics
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_task_loss += loss_dict['task'].item() * batch_size
        total_sparsity_loss += loss_dict['sparsity'].item() * batch_size
        total_quality_loss += loss_dict['quality'].item() * batch_size
        total_correct += correct
        total_samples += batch_size
        
        # Update progress bar
        progress_bar.set_postfix({
            'Loss': f"{loss.item():.4f}",
            'Acc': f"{correct/batch_size:.3f}"
        })
    
    # Calculate epoch metrics
    metrics = {
        'loss': total_loss / total_samples,
        'task_loss': total_task_loss / total_samples,
        'sparsity_loss': total_sparsity_loss / total_samples,
        'quality_loss': total_quality_loss / total_samples,
        'accuracy': total_correct / total_samples
    }
    
    return metrics

def validate_epoch(model: nn.Module, data_loader, loss_fn: nn.Module, 
                  device: torch.device) -> Dict:
    """
    Validate model
    
    Args:
        model: QADM-Net model
        data_loader: Validation data loader
        loss_fn: Loss function
        device: Device to run on
        
    Returns:
        Dictionary of validation metrics
    """
    model.eval()
    
    total_loss = 0.0
    total_task_loss = 0.0
    total_sparsity_loss = 0.0
    total_quality_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    all_modality_qualities = []
    all_depths = []
    
    with torch.no_grad():
        progress_bar = tqdm(data_loader, desc='Validation')
        
        for features, labels in progress_bar:
            # Move data to device
            features = [f.to(device) for f in features]
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(features, labels)
            
            # Compute loss
            loss, loss_dict = loss_fn(outputs, labels)
            
            # Compute accuracy
            predictions = torch.argmax(outputs['logits'], dim=1)
            correct = (predictions == labels).sum().item()
            
            # Collect modality information
            all_modality_qualities.extend(outputs['modality_qualities'])
            all_depths.extend(outputs['depths'])
            
            # Update metrics
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_task_loss += loss_dict['task'].item() * batch_size
            total_sparsity_loss += loss_dict['sparsity'].item() * batch_size
            total_quality_loss += loss_dict['quality'].item() * batch_size
            total_correct += correct
            total_samples += batch_size
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f"{loss.item():.4f}",
                'Acc': f"{correct/batch_size:.3f}"
            })
    
    # Calculate epoch metrics
    metrics = {
        'loss': total_loss / total_samples,
        'task_loss': total_task_loss / total_samples,
        'sparsity_loss': total_sparsity_loss / total_samples,
        'quality_loss': total_quality_loss / total_samples,
        'accuracy': total_correct / total_samples
    }
    
    # Add modality statistics
    if all_modality_qualities:
        for m in range(len(all_modality_qualities[0])):
            modality_quals = torch.cat([q[m].unsqueeze(0) for q in all_modality_qualities])
            metrics[f'modality_{m}_avg_quality'] = modality_quals.mean().item()
    
    if all_depths:
        for m in range(len(all_depths[0])):
            modality_depths = torch.cat([d[m].unsqueeze(0) for d in all_depths])
            metrics[f'modality_{m}_avg_depth'] = modality_depths.float().mean().item()
    
    return metrics

def train_model(config: Config):
    """
    Main training function
    
    Args:
        config: Configuration object
    """
    # Set random seed
    set_random_seed(config.seed)
    
    # Create data loaders
    print("Creating data loaders...")
    data_loaders = create_data_loaders(config)
    train_loader = data_loaders['train']
    val_loader = data_loaders['val']
    
    # Create model
    print("Initializing QADM-Net model...")
    model = QADMNet(
        input_dims=config.feature_dims,
        feature_dims=config.feature_dims,
        num_classes=config.num_classes,
        max_depth=config.max_depth,
        fusion_type='concat',
        temperature=config.temperature
    ).to(config.device)
    
    # Pre-optimize prototypes
    print("Pre-optimizing noise-free prototypes...")
    model.optimize_prototypes(train_loader, num_epochs=config.prototype_epochs)
    
    # Create loss function
    loss_fn = QADMLoss(
        task_weight=config.task_loss_weight,
        sparsity_weight=config.sparsity_loss_weight,
        quality_weight=config.quality_loss_weight
    )
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    # Create learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'task_loss': [],
        'sparsity_loss': [],
        'quality_loss': [],
        'learning_rate': []
    }
    
    # Best model tracking
    best_val_acc = 0.0
    patience_counter = 0
    
    # Training loop
    print(f"\nStarting training for {config.num_epochs} epochs...")
    print("="*60)
    
    for epoch in range(1, config.num_epochs + 1):
        print(f"\nEpoch {epoch}/{config.num_epochs}")
        print("-"*40)
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, loss_fn, optimizer, config.device
        )
        
        # Validate
        val_metrics = validate_epoch(
            model, val_loader, loss_fn, config.device
        )
        
        # Update learning rate
        scheduler.step(val_metrics['loss'])
        current_lr = optimizer.param_groups[0]['lr']
        
        # Update history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['task_loss'].append(train_metrics['task_loss'])
        history['sparsity_loss'].append(train_metrics['sparsity_loss'])
        history['quality_loss'].append(train_metrics['quality_loss'])
        history['learning_rate'].append(current_lr)
        
        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.3f}")
        print(f"  Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.3f}")
        print(f"  Learning Rate: {current_lr:.6f}")
        
        # Print modality statistics
        for m in range(config.num_modalities):
            if f'modality_{m}_avg_quality' in val_metrics:
                print(f"  Modality {m}: Quality={val_metrics[f'modality_{m}_avg_quality']:.3f}, "
                      f"Depth={val_metrics[f'modality_{m}_avg_depth']:.1f}")
        
        # Save checkpoint if best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_metrics['accuracy'],
                'val_loss': val_metrics['loss'],
                'config': config.get_config_dict(),
                'history': history
            }
            
            checkpoint_path = os.path.join(
                config.checkpoint_dir, f'best_model.pth'
            )
            torch.save(checkpoint, checkpoint_path)
            print(f"  ✓ Saved best model (Val Acc: {best_val_acc:.3f})")
        else:
            patience_counter += 1
        
        # Save periodic checkpoint
        if epoch % config.save_interval == 0:
            checkpoint_path = os.path.join(
                config.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth'
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'history': history
            }, checkpoint_path)
        
        # Early stopping
        if patience_counter >= config.patience:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            break
    
    # Save final model
    final_checkpoint_path = os.path.join(
        config.checkpoint_dir, 'final_model.pth'
    )
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'history': history
    }, final_checkpoint_path)
    
    # Save training history
    history_path = os.path.join(config.result_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    # Plot training history
    plot_path = os.path.join(config.result_dir, 'training_curves.png')
    plot_training_history(history, save_path=plot_path)
    
    print("\n" + "="*60)
    print("Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    print(f"Results saved to: {config.result_dir}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Train QADM-Net')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to config file')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu)')
    args = parser.parse_args()
    
    # Load configuration
    config = Config()
    
    # Override config with command line arguments
    if args.epochs:
        config.num_epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr
    if args.device:
        config.device = torch.device(args.device)
    
    # Print configuration
    config.print_config()
    
    # Train model
    train_model(config)

if __name__ == '__main__':
    main()
