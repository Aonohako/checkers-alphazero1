"""
AlphaZero Neural Network for Checkers
Dual-head architecture for policy and value prediction
"""
import numpy as np
from typing import Tuple, Optional
import os

# Try to import PyTorch, fall back to numpy-only implementation
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available. Using simplified numpy-only model.")


if TORCH_AVAILABLE:
    class ResidualBlock(nn.Module):
        """Residual block with two convolutional layers"""
        
        def __init__(self, channels: int):
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
            self.bn1 = nn.BatchNorm2d(channels)
            self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
            self.bn2 = nn.BatchNorm2d(channels)
        
        def forward(self, x):
            residual = x
            x = F.relu(self.bn1(self.conv1(x)))
            x = self.bn2(self.conv2(x))
            x = x + residual
            x = F.relu(x)
            return x


    class CheckersNet(nn.Module):
        """
        AlphaZero-style neural network for Checkers
        
        Input: 6 x 8 x 8 tensor
        - 6 channels for game state encoding
        
        Output:
        - Policy: 256-dimensional probability distribution over actions
        - Value: Scalar value in [-1, 1]
        """
        
        def __init__(self, 
                     input_channels: int = 6,
                     num_residual_blocks: int = 4,
                     num_channels: int = 128,
                     policy_channels: int = 2,
                     value_channels: int = 1,
                     policy_size: int = 256):
            super().__init__()
            
            self.input_channels = input_channels
            self.num_channels = num_channels
            self.policy_size = policy_size
            
            # Initial convolution
            self.conv_input = nn.Conv2d(input_channels, num_channels, 3, padding=1)
            self.bn_input = nn.BatchNorm2d(num_channels)
            
            # Residual tower
            self.residual_blocks = nn.ModuleList([
                ResidualBlock(num_channels) for _ in range(num_residual_blocks)
            ])
            
            # Policy head
            self.policy_conv = nn.Conv2d(num_channels, policy_channels, 1)
            self.policy_bn = nn.BatchNorm2d(policy_channels)
            self.policy_fc = nn.Linear(policy_channels * 8 * 8, policy_size)
            
            # Value head
            self.value_conv = nn.Conv2d(num_channels, value_channels, 1)
            self.value_bn = nn.BatchNorm2d(value_channels)
            self.value_fc1 = nn.Linear(value_channels * 8 * 8, 256)
            self.value_fc2 = nn.Linear(256, 1)
        
        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Forward pass
            
            Args:
                x: Input tensor of shape (batch, 6, 8, 8)
                
            Returns:
                (policy, value): Policy logits and value
            """
            # Input block
            x = F.relu(self.bn_input(self.conv_input(x)))
            
            # Residual tower
            for block in self.residual_blocks:
                x = block(x)
            
            # Policy head
            policy = F.relu(self.policy_bn(self.policy_conv(x)))
            policy = policy.view(policy.size(0), -1)
            policy = self.policy_fc(policy)
            
            # Value head
            value = F.relu(self.value_bn(self.value_conv(x)))
            value = value.view(value.size(0), -1)
            value = F.relu(self.value_fc1(value))
            value = torch.tanh(self.value_fc2(value))
            
            return policy, value.squeeze(-1)
        
        def predict(self, state: np.ndarray) -> Tuple[np.ndarray, float]:
            """
            Get policy and value predictions
            
            Args:
                state: State tensor of shape (batch, 6, 8, 8)
                
            Returns:
                (policy, value): Softmax policy and value
            """
            self.eval()
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state)
                if next(self.parameters()).is_cuda:
                    state_tensor = state_tensor.cuda()
                
                policy_logits, value = self(state_tensor)
                policy = F.softmax(policy_logits, dim=1)
                
                return policy.cpu().numpy(), value.cpu().numpy()
        
        def save(self, path: str):
            """Save model weights"""
            torch.save(self.state_dict(), path)
        
        def load(self, path: str):
            """Load model weights"""
            self.load_state_dict(torch.load(path, map_location='cpu'))


    class CheckersNetTrainer:
        """Trainer for CheckersNet"""
        
        def __init__(self, 
                     model: CheckersNet,
                     lr: float = 0.001,
                     weight_decay: float = 1e-4,
                     device: str = 'cpu'):
            self.model = model
            self.device = device
            
            if device == 'cuda' and torch.cuda.is_available():
                self.model = self.model.cuda()
            
            self.optimizer = optim.Adam(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        
        def train_step(self, 
                       states: np.ndarray,
                       target_policies: np.ndarray,
                       target_values: np.ndarray) -> dict:
            """
            Perform one training step
            
            Args:
                states: Batch of states (N, 6, 8, 8)
                target_policies: Target policy distributions (N, 256)
                target_values: Target values (N,)
                
            Returns:
                Dictionary with loss values
            """
            self.model.train()
            
            # Convert to tensors
            states = torch.FloatTensor(states)
            target_policies = torch.FloatTensor(target_policies)
            target_values = torch.FloatTensor(target_values)
            
            if self.device == 'cuda':
                states = states.cuda()
                target_policies = target_policies.cuda()
                target_values = target_values.cuda()
            
            # Forward pass
            policy_logits, values = self.model(states)
            
            # Policy loss (cross-entropy)
            policy_loss = F.cross_entropy(policy_logits, target_policies)
            
            # Value loss (MSE)
            value_loss = F.mse_loss(values, target_values)
            
            # Total loss
            total_loss = policy_loss + value_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            
            return {
                'total_loss': total_loss.item(),
                'policy_loss': policy_loss.item(),
                'value_loss': value_loss.item()
            }


else:
    # Numpy-only fallback implementation
    class CheckersNet:
        """Simple numpy-based neural network (fallback when PyTorch is unavailable)"""
        
        def __init__(self, policy_size: int = 256):
            self.policy_size = policy_size
            # Random weights for demonstration
            self.policy_weights = np.random.randn(6 * 8 * 8, policy_size) * 0.01
            self.value_weights = np.random.randn(6 * 8 * 8, 1) * 0.01
        
        def predict(self, state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            """Get predictions"""
            batch_size = state.shape[0]
            flat_state = state.reshape(batch_size, -1)
            
            # Policy
            policy_logits = flat_state @ self.policy_weights
            policy = self._softmax(policy_logits)
            
            # Value
            value_raw = flat_state @ self.value_weights
            value = np.tanh(value_raw).squeeze(-1)
            
            return policy, value
        
        def _softmax(self, x: np.ndarray) -> np.ndarray:
            exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
            return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        
        def save(self, path: str):
            np.savez(path, 
                     policy_weights=self.policy_weights,
                     value_weights=self.value_weights)
        
        def load(self, path: str):
            data = np.load(path)
            self.policy_weights = data['policy_weights']
            self.value_weights = data['value_weights']


    class CheckersNetTrainer:
        """Dummy trainer for numpy model"""
        
        def __init__(self, model, **kwargs):
            self.model = model
        
        def train_step(self, states, target_policies, target_values):
            # Simple gradient update (not proper training)
            return {'total_loss': 0.0, 'policy_loss': 0.0, 'value_loss': 0.0}


def create_model(device: str = 'cpu') -> CheckersNet:
    """Create a new CheckersNet model"""
    model = CheckersNet()
    return model


def load_model(path: str, device: str = 'cpu') -> Optional[CheckersNet]:
    """Load a model from file"""
    if not os.path.exists(path):
        return None
    
    model = CheckersNet()
    model.load(path)
    return model
