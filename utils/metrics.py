"""
Evaluation metrics for QADM-Net
"""
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from typing import Union, Tuple, Dict

def compute_accuracy(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute classification accuracy
    
    Args:
        predictions: Predicted class labels or logits
        labels: True class labels
        
    Returns:
        Accuracy score
    """
    if predictions.dim() > 1:
        # Convert logits to predictions
        predictions = torch.argmax(predictions, dim=1)
    
    correct = (predictions == labels).float().sum()
    total = labels.size(0)
    accuracy = (correct / total).item()
    
    return accuracy


def compute_confusion_matrix(predictions: torch.Tensor, labels: torch.Tensor, 
                            num_classes: int) -> np.ndarray:
    """
    Compute confusion matrix
    
    Args:
        predictions: Predicted class labels or logits
        labels: True class labels
        num_classes: Number of classes
        
    Returns:
        Confusion matrix
    """
    if predictions.dim() > 1:
        predictions = torch.argmax(predictions, dim=1)
    
    pred_np = predictions.cpu().numpy()
    label_np = labels.cpu().numpy()
    
    cm = confusion_matrix(label_np, pred_np, labels=list(range(num_classes)))
    
    return cm


def compute_per_class_accuracy(predictions: torch.Tensor, labels: torch.Tensor, 
                              num_classes: int) -> Dict[int, float]:
    """
    Compute per-class accuracy
    
    Args:
        predictions: Predicted class labels or logits
        labels: True class labels
        num_classes: Number of classes
        
    Returns:
        Dictionary mapping class index to accuracy
    """
    if predictions.dim() > 1:
        predictions = torch.argmax(predictions, dim=1)
    
    per_class_acc = {}
    
    for c in range(num_classes):
        class_mask = (labels == c)
        if class_mask.sum() > 0:
            class_predictions = predictions[class_mask]
            class_labels = labels[class_mask]
            class_acc = (class_predictions == class_labels).float().mean().item()
            per_class_acc[c] = class_acc
        else:
            per_class_acc[c] = 0.0
    
    return per_class_acc


def compute_f1_score(predictions: torch.Tensor, labels: torch.Tensor, 
                     num_classes: int, average: str = 'weighted') -> float:
    """
    Compute F1 score
    
    Args:
        predictions: Predicted class labels or logits
        labels: True class labels
        num_classes: Number of classes
        average: Averaging method ('weighted', 'macro', 'micro')
        
    Returns:
        F1 score
    """
    if predictions.dim() > 1:
        predictions = torch.argmax(predictions, dim=1)
    
    pred_np = predictions.cpu().numpy()
    label_np = labels.cpu().numpy()
    
    # Compute precision, recall, and F1 for each class
    report = classification_report(
        label_np, pred_np, 
        labels=list(range(num_classes)),
        output_dict=True,
        zero_division=0
    )
    
    if average == 'weighted':
        f1 = report['weighted avg']['f1-score']
    elif average == 'macro':
        f1 = report['macro avg']['f1-score']
    else:  # micro
        f1 = report['accuracy']
    
    return f1


def compute_modality_performance(model_outputs: Dict, labels: torch.Tensor) -> Dict:
    """
    Compute performance metrics for each modality
    
    Args:
        model_outputs: Dictionary containing model outputs
        labels: True class labels
        
    Returns:
        Dictionary of modality-wise metrics
    """
    metrics = {}
    
    # Modality quality scores
    if 'modality_qualities' in model_outputs:
        modality_qualities = model_outputs['modality_qualities']
        for m, quality in enumerate(modality_qualities):
            metrics[f'modality_{m}_avg_quality'] = quality.mean().item()
            metrics[f'modality_{m}_std_quality'] = quality.std().item()
    
    # Depth statistics
    if 'depths' in model_outputs:
        depths = model_outputs['depths']
        for m, depth in enumerate(depths):
            metrics[f'modality_{m}_avg_depth'] = depth.float().mean().item()
            metrics[f'modality_{m}_max_depth'] = depth.max().item()
            metrics[f'modality_{m}_min_depth'] = depth.min().item()
    
    return metrics


def compute_robustness_metrics(clean_acc: float, noisy_accs: Dict[float, float]) -> Dict:
    """
    Compute robustness metrics across different noise levels
    
    Args:
        clean_acc: Accuracy on clean data
        noisy_accs: Dictionary mapping noise level to accuracy
        
    Returns:
        Dictionary of robustness metrics
    """
    metrics = {
        'clean_accuracy': clean_acc,
        'avg_noisy_accuracy': np.mean(list(noisy_accs.values())),
        'robustness_gap': clean_acc - np.mean(list(noisy_accs.values()))
    }
    
    # Add individual noise level accuracies
    for noise_level, acc in noisy_accs.items():
        metrics[f'acc_noise_{noise_level}'] = acc
        metrics[f'gap_noise_{noise_level}'] = clean_acc - acc
    
    # Compute robustness score (area under noise-accuracy curve)
    if len(noisy_accs) > 1:
        noise_levels = sorted(noisy_accs.keys())
        accuracies = [noisy_accs[level] for level in noise_levels]
        # Approximate area under curve
        robustness_score = np.trapz(accuracies, noise_levels)
        metrics['robustness_score'] = robustness_score
    
    return metrics
