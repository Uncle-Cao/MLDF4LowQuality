"""
Layer-wise Greedy Parameters (LGP) Module
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict
import numpy as np

class LGPModule(nn.Module):
    """
    Layer-wise Greedy Parameters Module
    
    Uses LSTM to predict optimal parameters for each network layer,
    maximizing feature quality gain at each layer.
    """
    
    def __init__(self, num_modalities: int, feature_dims: List[int], 
                 max_depth: int, hidden_dim: int = 256):
        """
        Initialize LGP module
        
        Args:
            num_modalities: Number of modalities
            feature_dims: Feature dimensions for each modality
            max_depth: Maximum network depth
            hidden_dim: Hidden dimension for LSTM
        """
        super(LGPModule, self).__init__()
        
        self.num_modalities = num_modalities
        self.feature_dims = feature_dims
        self.max_depth = max_depth
        self.hidden_dim = hidden_dim
        
        # Calculate total input dimension (all modalities concatenated)
        self.total_feature_dim = sum(feature_dims)
        
        # LSTM for parameter prediction
        self.lstm = nn.LSTM(
            input_size=self.total_feature_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # Modality-specific parameter decoders
        self.param_decoders = nn.ModuleList()
        for m in range(num_modalities):
            decoder = ParameterDecoder(
                hidden_dim=hidden_dim,
                feature_dim=feature_dims[m]
            )
            self.param_decoders.append(decoder)
        
        # Quality predictor for greedy optimization
        self.quality_predictor = nn.ModuleList()
        for m in range(num_modalities):
            predictor = nn.Sequential(
                nn.Linear(feature_dims[m], feature_dims[m] // 2),
                nn.ReLU(),
                nn.Linear(feature_dims[m] // 2, feature_dims[m]),
                nn.Sigmoid()
            )
            self.quality_predictor.append(predictor)
    
    def construct_layer_input(self, features: List[torch.Tensor], depths: List[torch.Tensor], 
                             layer_idx: int) -> torch.Tensor:
        """
        Construct input for a specific layer considering different depths
        
        Args:
            features: List of current features for each modality
            depths: List of depth values for each modality
            layer_idx: Current layer index
            
        Returns:
            Concatenated input tensor for the layer
        """
        batch_size = features[0].size(0)
        auxiliary_inputs = []
        
        for m in range(self.num_modalities):
            # Check if this modality is still active at current layer
            active_mask = (depths[m] >= layer_idx).float().unsqueeze(1)
            
            # Use feature if active, otherwise use zeros
            aux_input = features[m] * active_mask
            auxiliary_inputs.append(aux_input)
        
        # Concatenate all modality inputs
        layer_input = torch.cat(auxiliary_inputs, dim=1)
        
        return layer_input
    
    def predict_layer_parameters(self, layer_input: torch.Tensor, 
                                lstm_state: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[Dict, Tuple]:
        """
        Predict parameters for current layer
        
        Args:
            layer_input: Input tensor for current layer
            lstm_state: LSTM hidden and cell states
            
        Returns:
            Tuple of (parameters dict, new lstm state)
        """
        # Add time dimension for LSTM
        layer_input = layer_input.unsqueeze(1)  # [batch_size, 1, total_feature_dim]
        
        # Pass through LSTM
        lstm_output, new_lstm_state = self.lstm(layer_input, lstm_state)
        lstm_output = lstm_output.squeeze(1)  # [batch_size, hidden_dim]
        
        # Decode parameters for each modality
        parameters = {}
        for m in range(self.num_modalities):
            params = self.param_decoders[m](lstm_output)
            parameters[f'modality_{m}'] = params
        
        return parameters, new_lstm_state
    
    def compute_quality_gain(self, features_before: torch.Tensor, features_after: torch.Tensor,
                            feature_qualities: torch.Tensor) -> torch.Tensor:
        """
        Compute quality gain after applying network block
        
        Args:
            features_before: Features before transformation
            features_after: Features after transformation
            feature_qualities: Feature-level quality scores
            
        Returns:
            Quality gain value
        """
        # Estimate quality improvement
        quality_before = (features_before * feature_qualities).mean(dim=1)
        quality_after = (features_after * feature_qualities).mean(dim=1)
        
        # Compute gain (ensure non-negative)
        quality_gain = F.relu(quality_after - quality_before)
        
        return quality_gain.mean()
    
    def forward(self, features: List[torch.Tensor], depths: List[torch.Tensor],
                feature_qualities: List[torch.Tensor]) -> Tuple[List[torch.Tensor], Dict, torch.Tensor]:
        """
        Forward pass to process features through dynamic layers
        
        Args:
            features: List of input features for each modality
            depths: List of depth values for each modality
            feature_qualities: List of feature-level quality scores
            
        Returns:
            Tuple of (processed features, all parameters, total sparsity loss)
        """
        batch_size = features[0].size(0)
        current_features = [f.clone() for f in features]
        all_parameters = {}
        total_sparsity = 0.0
        total_quality_gain = 0.0
        
        # Initialize LSTM state
        h0 = torch.zeros(2, batch_size, self.hidden_dim).to(features[0].device)
        c0 = torch.zeros(2, batch_size, self.hidden_dim).to(features[0].device)
        lstm_state = (h0, c0)
        
        # Process layer by layer
        for layer_idx in range(1, self.max_depth + 1):
            # Construct input for current layer
            layer_input = self.construct_layer_input(current_features, depths, layer_idx)
            
            # Predict parameters for current layer
            layer_params, lstm_state = self.predict_layer_parameters(layer_input, lstm_state)
            all_parameters[f'layer_{layer_idx}'] = layer_params
            
            # Apply network blocks for each modality
            for m in range(self.num_modalities):
                # Check if this modality is active at current layer
                active_mask = (depths[m] >= layer_idx).float()
                
                if active_mask.sum() > 0:
                    # Get parameters for this modality
                    params = layer_params[f'modality_{m}']
                    weight = params['weight']
                    bias = params['bias']
                    
                    # Apply network block transformation
                    features_before = current_features[m].clone()
                    
                    # Compute informative features
                    informative = torch.sigmoid(
                        torch.matmul(current_features[m], weight.t()) + bias
                    )
                    
                    # Apply feature enhancement (element-wise multiplication)
                    enhanced = current_features[m] * informative
                    
                    # Apply only to active samples
                    current_features[m] = (
                        enhanced * active_mask.unsqueeze(1) +
                        current_features[m] * (1 - active_mask.unsqueeze(1))
                    )
                    
                    # Compute quality gain
                    if feature_qualities is not None:
                        gain = self.compute_quality_gain(
                            features_before, current_features[m], feature_qualities[m]
                        )
                        total_quality_gain += gain
                    
                    # Add sparsity loss
                    sparsity = informative.abs().mean()
                    total_sparsity += sparsity
        
        # Average sparsity across layers
        total_sparsity = total_sparsity / (self.max_depth * self.num_modalities)
        
        return current_features, all_parameters, total_sparsity


class ParameterDecoder(nn.Module):
    """
    Decoder to generate network block parameters from LSTM output
    """
    
    def __init__(self, hidden_dim: int, feature_dim: int):
        """
        Initialize parameter decoder
        
        Args:
            hidden_dim: Hidden dimension from LSTM
            feature_dim: Feature dimension for the modality
        """
        super(ParameterDecoder, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.feature_dim = feature_dim
        
        # Decoders for weight and bias
        self.weight_decoder = nn.Sequential(
            nn.Linear(hidden_dim, feature_dim * feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim * feature_dim // 2, feature_dim * feature_dim)
        )
        
        self.bias_decoder = nn.Sequential(
            nn.Linear(hidden_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, feature_dim)
        )
    
    def forward(self, hidden: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Decode parameters from hidden state
        
        Args:
            hidden: Hidden state from LSTM [batch_size, hidden_dim]
            
        Returns:
            Dictionary containing weight and bias parameters
        """
        batch_size = hidden.size(0)
        
        # Decode weight matrix
        weight = self.weight_decoder(hidden)
        weight = weight.view(batch_size, self.feature_dim, self.feature_dim)
        
        # Decode bias vector
        bias = self.bias_decoder(hidden)
        bias = bias.view(batch_size, self.feature_dim)
        
        # Apply regularization
        weight = torch.tanh(weight) * 0.1  # Small weights for stability
        bias = torch.tanh(bias) * 0.1
        
        return {
            'weight': weight,
            'bias': bias
        }
