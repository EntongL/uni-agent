import torch
import triton
import triton.language as tl


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        x = torch.log(x)
        x = torch.einsum(self.einsum_expr, x)
        return x
