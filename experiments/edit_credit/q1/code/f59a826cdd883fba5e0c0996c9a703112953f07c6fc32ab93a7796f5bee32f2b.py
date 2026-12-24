import torch


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr="ij->ji"):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        x = torch.log(x)
        x = torch.einsum(self.einsum_expr, x)
        return x
