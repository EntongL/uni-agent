import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Simple model that performs a Sigmoid activation.
    """
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Sigmoid activation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with Sigmoid applied, same shape as input.
        """
        return torch.sigmoid(x)

batch_size = 4096
dim = 393216

def get_inputs():
    torch.manual_seed(1923228184)
    x = torch.rand(192, 3072, dtype=torch.float32)
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed
