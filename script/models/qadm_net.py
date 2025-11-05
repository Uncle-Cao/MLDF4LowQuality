"""
QADM-Net: Quality-Aware Dynamic Multi-modal Network
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Optional

from .nfce import NFCEModule
from .gcnd import GCNDModule
from .lgp import LGPModule
from .network_blocks import ModalityEncoder, MultiModalFusion, Classifier

class QADMNet(nn.Module):
    """
    QADM-Net main model integrating all three modules:
    - NFCE: Noise-free Confidence Estimation
    - GCND: Global Confidence Normalized Depth
    - LGP: Layer-wise Greedy Parameters
    """
    
    def __init__(self, input_dims: List[int], feature_dims: List[int], 
                 num_classes: int, max_depth: int = 5, 
                 fusion_type: str = 'concat', temperature: float = 0.1):
        """
        Initialize QADM-Net
        
        Args:
            input_dims: Input dimensions for each modality
            feature_dims: Feature dimensions for each modality after encoding
            num_classes: Number of classification classes
            max_depth: Maximum network depth
            fusion_type: Type of multi-modal fusion
            temperature: Temperature for prototype learning
        """
        super(QADMNet, self).__init__()
        
        self.num_modalities = len(input_dims)
        self.input_dims = input_dims
        self.feature_dims = feature_dims
        self.num_classes = num_classes
        self.max_depth = max_depth
        
        # Modality encoders
        self.encoders = nn.ModuleList()
        for i in range(self.num_modalities):
            encoder = ModalityEncoder(
                input_dim=input_dims[i],
                output_dim=feature_dims[i]
            )
            self.encoders.append(encoder)
        
        # Three core modules
        self.nfce = NFCEModule(
            num_classes=num_classes,
            num_modalities=self.num_modalities,
            feature_dims=feature_dims,
            temperature=temperature
        )
        
        self.gcnd = GCNDModule(
            num_modalities=self.num_modalities,
            max_depth=max_depth
        )
        
        self.lgp = LGPModule(
            num_modalities=self.num_modalities,
            feature_dims=feature_dims,
            max_depth=max_depth
        )
        
        # Fusion and classifier
        self.fusion = MultiModalFusion(
            feature_dims=feature_dims,
            output_dim=sum(feature_dims),
            fusion_type=fusion_type
        )
        
        self.classifier = Classifier(
            input_dim=sum(feature_dims),
            num_classes=num_classes
        )
        
        # Training mode flag
        self.training_mode = True
    
    def encode_modalities(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Encode raw inputs to feature representations
        
        Args:
            inputs: List of raw input tensors for each modality
            
        Returns:
            List of encoded feature tensors
        """
        features = []
        for i, x in enumerate(inputs):
            encoded = self.encoders[i](x)
            features.append(encoded)
        return features
    
    def forward(self, inputs: List[torch.Tensor], labels: Optional[torch.Tensor] = None) -> Dict:
        """
        Forward pass of QADM-Net
        
        Args:
            inputs: List of input tensors for each modality
            labels: Optional class labels (required for training)
            
        Returns:
            Dictionary containing:
                - logits: Classification logits
                - modality_qualities: Quality scores for each modality
                - feature_qualities: Feature-level quality scores
                - depths: Assigned depths for each modality
                - sparsity_loss: Sparsity regularization loss
        """
        batch_size = inputs[0].size(0)
        
        # Step 1: Encode modalities
        features = self.encode_modalities(inputs)
        
        # Step 2: NFCE - Estimate quality
        if labels is not None:
            modality_qualities, feature_qualities = self.nfce(features, labels)
        else:
            # During inference without labels, use predicted labels
            with torch.no_grad():
                temp_fused = torch.cat(features, dim=1)
                temp_logits = self.classifier(self.fusion([f.detach() for f in features]))
                predicted_labels = torch.argmax(temp_logits, dim=1)
            modality_qualities, feature_qualities = self.nfce(features, predicted_labels)
        
        # Step 3: GCND - Determine dynamic depths
        depths = self.gcnd(modality_qualities, training=self.training)
        
        # Step 4: LGP - Process features through dynamic layers
        processed_features, parameters, sparsity_loss = self.lgp(
            features, depths, feature_qualities
        )
        
        # Step 5: Fusion and classification
        fused_features = self.fusion(processed_features)
        logits = self.classifier(fused_features)
        
        # Prepare output dictionary
        output = {
            'logits': logits,
            'modality_qualities': modality_qualities,
            'feature_qualities': feature_qualities,
            'depths': depths,
            'sparsity_loss': sparsity_loss,
            'processed_features': processed_features
        }
        
        return output
    
    def compute_loss(self, output: Dict, labels: torch.Tensor, config) -> Dict:
        """
        Compute total loss and individual loss components
        
        Args:
            output: Output dictionary from forward pass
            labels: True class labels
            config: Configuration object with loss weights
            
        Returns:
            Dictionary containing total loss and individual components
        """
        # Classification loss
        task_loss = F.cross_entropy(output['logits'], labels)
        
        # Sparsity loss
        sparsity_loss = output['sparsity_loss']
        
        # Quality gain loss (negative because we want to maximize gain)
        quality_gain_loss = 0.0
        if 'feature_qualities' in output and output['feature_qualities'] is not None:
            for i in range(self.num_modalities):
                initial_quality = output['feature_qualities'][i].mean()
                processed_features = output['processed_features'][i]
                # Estimate quality after processing (simplified)
                final_quality = torch.sigmoid(processed_features.mean(dim=1)).mean()
                gain = final_quality - initial_quality
                quality_gain_loss -= gain  # Negative because we maximize
        
        # Total loss
        total_loss = (
            config.task_loss_weight * task_loss +
            config.sparsity_loss_weight * sparsity_loss +
            config.quality_loss_weight * quality_gain_loss
        )
        
        loss_dict = {
            'total': total_loss,
            'task': task_loss,
            'sparsity': sparsity_loss,
            'quality': quality_gain_loss
        }
        
        return loss_dict
    
    def optimize_prototypes(self, train_loader, num_epochs: int = 50):
        """
        Pre-optimize prototypes in NFCE module
        
        Args:
            train_loader: DataLoader for training data
            num_epochs: Number of optimization epochs
        """
        print("Optimizing noise-free prototypes...")
        self.nfce.optimize_prototypes(train_loader, num_epochs)
    
    def get_depth_statistics(self, depths: List[torch.Tensor]) -> Dict:
        """
        Get statistics about assigned depths
        
        Args:
            depths: List of depth tensors
            
        Returns:
            Statistics dictionary
        """
        return self.gcnd.get_depth_distribution(depths)
