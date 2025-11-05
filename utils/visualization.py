"""
Visualization utilities for QADM-Net
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from typing import Dict, List, Optional
import os

def plot_training_history(history: Dict, save_path: Optional[str] = None):
    """
    Plot training history
    
    Args:
        history: Dictionary containing training metrics
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot loss
    if 'train_loss' in history:
        axes[0, 0].plot(history['train_loss'], label='Train Loss')
    if 'val_loss' in history:
        axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot accuracy
    if 'train_acc' in history:
        axes[0, 1].plot(history['train_acc'], label='Train Acc')
    if 'val_acc' in history:
        axes[0, 1].plot(history['val_acc'], label='Val Acc')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Plot component losses
    if 'task_loss' in history:
        axes[1, 0].plot(history['task_loss'], label='Task Loss')
    if 'sparsity_loss' in history:
        axes[1, 0].plot(history['sparsity_loss'], label='Sparsity Loss')
    if 'quality_loss' in history:
        axes[1, 0].plot(history['quality_loss'], label='Quality Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].set_title('Loss Components')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Plot learning rate if available
    if 'learning_rate' in history:
        axes[1, 1].plot(history['learning_rate'])
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()


def plot_depth_distribution(depths: List[torch.Tensor], num_modalities: int, 
                           max_depth: int, save_path: Optional[str] = None):
    """
    Plot distribution of assigned depths for each modality
    
    Args:
        depths: List of depth tensors for each modality
        num_modalities: Number of modalities
        max_depth: Maximum depth
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(1, num_modalities, figsize=(5*num_modalities, 4))
    
    if num_modalities == 1:
        axes = [axes]
    
    for m in range(num_modalities):
        depth_np = depths[m].cpu().numpy()
        
        # Plot histogram
        axes[m].hist(depth_np, bins=np.arange(1, max_depth+2)-0.5, 
                     edgecolor='black', alpha=0.7)
        axes[m].set_xlabel('Network Depth')
        axes[m].set_ylabel('Frequency')
        axes[m].set_title(f'Modality {m+1} Depth Distribution')
        axes[m].set_xticks(range(1, max_depth+1))
        axes[m].grid(True, alpha=0.3)
        
        # Add statistics
        mean_depth = np.mean(depth_np)
        std_depth = np.std(depth_np)
        axes[m].axvline(mean_depth, color='red', linestyle='--', 
                       label=f'Mean: {mean_depth:.2f}')
        axes[m].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()


def plot_quality_scores(modality_qualities: List[torch.Tensor], 
                       feature_qualities: Optional[List[torch.Tensor]] = None,
                       save_path: Optional[str] = None):
    """
    Plot quality scores for each modality
    
    Args:
        modality_qualities: List of modality-level quality scores
        feature_qualities: Optional list of feature-level quality scores
        save_path: Optional path to save the plot
    """
    num_modalities = len(modality_qualities)
    
    if feature_qualities is not None:
        fig, axes = plt.subplots(2, num_modalities, figsize=(5*num_modalities, 8))
    else:
        fig, axes = plt.subplots(1, num_modalities, figsize=(5*num_modalities, 4))
        axes = axes.reshape(1, -1)
    
    if num_modalities == 1:
        axes = axes.reshape(-1, 1)
    
    # Plot modality-level qualities
    for m in range(num_modalities):
        quality_np = modality_qualities[m].cpu().numpy()
        
        axes[0, m].hist(quality_np, bins=30, edgecolor='black', alpha=0.7)
        axes[0, m].set_xlabel('Quality Score')
        axes[0, m].set_ylabel('Frequency')
        axes[0, m].set_title(f'Modality {m+1} Quality Distribution')
        axes[0, m].axvline(np.mean(quality_np), color='red', linestyle='--',
                          label=f'Mean: {np.mean(quality_np):.3f}')
        axes[0, m].legend()
        axes[0, m].grid(True, alpha=0.3)
    
    # Plot feature-level qualities if available
    if feature_qualities is not None:
        for m in range(num_modalities):
            feat_quality_np = feature_qualities[m].cpu().numpy()
            
            # Plot heatmap of feature qualities
            if feat_quality_np.ndim == 2:
                im = axes[1, m].imshow(feat_quality_np.T, aspect='auto', cmap='RdYlGn')
                axes[1, m].set_xlabel('Sample Index')
                axes[1, m].set_ylabel('Feature Dimension')
                axes[1, m].set_title(f'Modality {m+1} Feature Quality Heatmap')
                plt.colorbar(im, ax=axes[1, m])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(cm: np.ndarray, class_names: Optional[List[str]] = None,
                         save_path: Optional[str] = None):
    """
    Plot confusion matrix
    
    Args:
        cm: Confusion matrix
        class_names: Optional list of class names
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(10, 8))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Plot heatmap
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Normalized Confusion Matrix')
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()


def plot_robustness_curve(noise_levels: List[float], accuracies: List[float],
                         save_path: Optional[str] = None):
    """
    Plot robustness curve (accuracy vs noise level)
    
    Args:
        noise_levels: List of noise levels
        accuracies: List of corresponding accuracies
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(8, 6))
    
    plt.plot(noise_levels, accuracies, 'o-', linewidth=2, markersize=8)
    plt.xlabel('Noise Level')
    plt.ylabel('Accuracy')
    plt.title('Model Robustness to Noise')
    plt.grid(True, alpha=0.3)
    
    # Add area under curve
    auc = np.trapz(accuracies, noise_levels)
    plt.fill_between(noise_levels, accuracies, alpha=0.3, 
                     label=f'AUC: {auc:.3f}')
    plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()


def plot_parameter_distribution(parameters: Dict, save_path: Optional[str] = None):
    """
    Plot distribution of predicted parameters
    
    Args:
        parameters: Dictionary of parameters from LGP
        save_path: Optional path to save the plot
    """
    num_layers = len(parameters)
    
    fig, axes = plt.subplots(2, num_layers, figsize=(4*num_layers, 8))
    
    if num_layers == 1:
        axes = axes.reshape(-1, 1)
    
    for i, (layer_name, layer_params) in enumerate(parameters.items()):
        # Plot weight distribution
        for modality_params in layer_params.values():
            if 'weight' in modality_params:
                weight = modality_params['weight'].cpu().numpy().flatten()
                axes[0, i].hist(weight, bins=30, alpha=0.5, 
                              label=f'Layer {i+1}')
        
        axes[0, i].set_xlabel('Weight Value')
        axes[0, i].set_ylabel('Frequency')
        axes[0, i].set_title(f'Layer {i+1} Weight Distribution')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
        
        # Plot bias distribution
        for modality_params in layer_params.values():
            if 'bias' in modality_params:
                bias = modality_params['bias'].cpu().numpy().flatten()
                axes[1, i].hist(bias, bins=30, alpha=0.5,
                              label=f'Layer {i+1}')
        
        axes[1, i].set_xlabel('Bias Value')
        axes[1, i].set_ylabel('Frequency')
        axes[1, i].set_title(f'Layer {i+1} Bias Distribution')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()
