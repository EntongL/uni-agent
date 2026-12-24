import torch
import triton
import triton.language as tl


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        xs = torch.cumsum(x, self.dim)
        grid = torch.meshgrid(
            *[torch.arange(size, device=xs.device, dtype=xs.dtype)
              for size in xs.shape[1:]], indexing="ij")
        grid = torch.stack(grid, dim=0)
        return xs + grid
