import torch
import torch.nn as nn

class Model(nn.Module):
    """
    A model that computes Cross Entropy Loss for multi-class classification tasks.

    Parameters:
        None
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, predictions, targets):
        return torch.nn.functional.cross_entropy(predictions, targets)

batch_size = 32768
num_classes = 4096
input_shape = (num_classes,)
dim = 1

def get_inputs():
    torch.manual_seed(1923258205)
    predictions = torch.rand(96, 48, dtype=torch.float32)
    targets = torch.randint(0, 48, [96], dtype=torch.int64)
    return [predictions, targets]

def get_init_inputs():
    return []
