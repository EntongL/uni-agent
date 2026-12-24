import torch
import torch.nn as nn

class Model(nn.Module):
    """
    A model that computes the Mean Squared Error loss for regression tasks.

    Parameters:
        None
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, predictions, targets):
        return torch.mean((predictions - targets) ** 2)

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    torch.manual_seed(1923218177)
    predictions = torch.rand(48, 192, dtype=torch.float32)
    targets = torch.rand(48, 192, dtype=torch.float32)
    return [predictions, targets]

def get_init_inputs():
    return []
