import torch


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        x = torch.bmm(x, y)
        x = torch.count_nonzero(x, dim=self.dim)
        return x
